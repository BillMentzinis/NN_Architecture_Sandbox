"""FastAPI entry point. Run from /backend: ``uvicorn main:app --reload``."""

from __future__ import annotations

from typing import Annotated, Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from engines.code_to_graph import CodeToGraphError, candidate_devices, code_to_graph
from schemas.ir import GraphIR

app = FastAPI(title="NN Architecture Sandbox API", version="0.1.0")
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
    }


# Sync handler: FastAPI runs it in a worker thread, so tracing never blocks the event loop.
@app.post("/api/code-to-graph", response_model=GraphIR)
def code_to_graph_endpoint(req: CodeToGraphRequest) -> GraphIR:
    try:
        return code_to_graph(req.code, req.class_name, req.input_shape, req.depth)
    except CodeToGraphError as exc:
        raise HTTPException(status_code=400, detail=exc.to_dict()) from exc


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
