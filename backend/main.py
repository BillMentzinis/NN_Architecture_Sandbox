"""FastAPI entry point. Run from /backend: ``uvicorn main:app --reload``."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated, Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from engines.code_to_graph import CodeToGraphError, candidate_devices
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


class CodeToGraphRequest(BaseModel):
    code: str = Field(min_length=1, max_length=200_000)
    class_name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    input_shape: list[Annotated[int, Field(gt=0)]] = Field(min_length=1, max_length=8)
    depth: int = Field(default=2, ge=1, le=32)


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
            code=req.code, class_name=req.class_name, input_shape=req.input_shape, depth=req.depth
        )
    except CodeToGraphError as exc:
        raise HTTPException(status_code=400, detail=exc.to_dict()) from exc
    return GraphIR.model_validate(payload)


@app.post("/api/graph-to-code")
def graph_to_code(graph: GraphIR) -> dict[str, Any]:
    """Phase 3 placeholder."""
    return {
        "status": "not_implemented",
        "phase": 3,
        "code": f"# Graph -> Code for '{graph.model_name}' arrives in Phase 3.\n",
    }


@app.post("/api/validate-shapes")
def validate_shapes(graph: GraphIR) -> dict[str, Any]:
    """Phase 3 placeholder."""
    return {"valid": True, "errors": []}
