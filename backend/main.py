"""FastAPI entry point. Run from /backend: ``uvicorn main:app --reload``."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from engines.code_to_graph import CodeToGraphError, candidate_devices
from engines.graph_to_code import CodegenError, graph_to_code
from engines.sandbox import TraceWorker
from schemas.ir import GraphIR

# User code never runs in this process: it goes to a killable worker (engines/sandbox.py).
worker = TraceWorker()


@asynccontextmanager
async def lifespan(_: FastAPI):
    worker.start()  # warm up (torch import) while the server finishes starting
    yield
    worker.close()


app = FastAPI(title="NN Architecture Sandbox API", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


Shape = Annotated[list[Annotated[int, Field(gt=0)]], Field(min_length=1, max_length=8)]
DType = Literal["float32", "float16", "bfloat16", "float64", "int64", "int32", "bool"]


class InputSpecModel(BaseModel):
    shape: Shape
    dtype: DType = "float32"


class CodeToGraphRequest(BaseModel):
    code: str = Field(min_length=1, max_length=200_000)
    class_name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    # One spec per forward argument. ``input_shape`` is the legacy one-float-input shorthand.
    inputs: list[InputSpecModel] | None = Field(default=None, min_length=1, max_length=8)
    input_shape: Shape | None = None
    init_args: str = Field(default="", max_length=2_000)
    depth: int = Field(default=2, ge=1, le=32)

    @model_validator(mode="after")
    def _exactly_one_input_form(self) -> CodeToGraphRequest:
        if (self.inputs is None) == (self.input_shape is None):
            raise ValueError("provide exactly one of 'inputs' or 'input_shape'")
        if self.inputs is None:
            self.inputs = [InputSpecModel(shape=self.input_shape)]
        return self


@app.get("/api/health")
def health() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    return {
        "status": "ok",
        "torch": torch.__version__,
        "cuda": cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "trace_devices": candidate_devices(),
        "trace_timeout_s": worker.timeout_s,
    }


# Sync handler: FastAPI runs it in a worker thread, so waiting on the sandbox never
# blocks the event loop.
@app.post("/api/code-to-graph", response_model=GraphIR)
def code_to_graph_endpoint(req: CodeToGraphRequest) -> GraphIR:
    try:
        payload = worker.run(
            code=req.code,
            class_name=req.class_name,
            inputs=[spec.model_dump() for spec in req.inputs or []],
            depth=req.depth,
            init_args=req.init_args,
        )
    except CodeToGraphError as exc:
        raise HTTPException(status_code=400, detail=exc.to_dict()) from exc
    return GraphIR.model_validate(payload)


@app.post("/api/graph-to-code")
def graph_to_code_endpoint(graph: GraphIR) -> dict[str, Any]:
    """Generate Python from a graph. Pure text generation, so it runs in this process."""
    try:
        result = graph_to_code(graph)
    except CodegenError as exc:
        raise HTTPException(status_code=400, detail=exc.to_dict()) from exc
    return {
        "code": result.code,
        "class_name": result.class_name,
        "warnings": result.warnings,
        # 1-based line -> node id ("module:<q>" for __init__ lines), for editor highlighting
        "line_map": {str(line): tag for line, tag in result.line_map.items()},
    }


@app.post("/api/validate-shapes")
def validate_shapes(graph: GraphIR) -> dict[str, Any]:
    """Recompute every node's shape by running the generated code (in the sandbox worker).

    Returns ``{valid, device, errors: [{node_id, message}], shapes: {node_id: shapes},
    mismatches: [{node_id, expected, actual}]}``.
    """
    try:
        return worker.run(task="validate", graph=graph.model_dump(mode="json"))
    except CodeToGraphError as exc:
        raise HTTPException(status_code=400, detail=exc.to_dict()) from exc
