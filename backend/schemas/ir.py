"""Unified JSON Graph IR.

This module is the single source of truth for the graph exchange format. The
TypeScript mirror lives in ``frontend/src/types/ir.ts`` and must be kept in sync.

Conventions
-----------
* ``nodes`` is a tree: top-level nodes live in ``GraphIR.nodes``; expanded
  sub-modules carry their internals in ``IRNode.children``.
* ``edges`` is a flat list over the *whole* tree. Edge endpoints are always the
  ids of leaf nodes (``io`` / ``primitive`` / ``op`` / depth-limited ``module``),
  never of an expanded container. A UI that collapses a container re-routes the
  edges to that container itself.
* ``source_ref`` is the module's qualified name (e.g. ``"features.0"``) for
  ``module`` / ``primitive`` nodes, and ``"line:<n>"`` (line in the submitted
  snippet) for ``op`` nodes when it can be determined.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

NodeType = Literal["primitive", "module", "op", "io"]


class IRNode(BaseModel):
    id: str
    label: str
    type: NodeType
    params: dict[str, Any] = Field(default_factory=dict)
    input_shapes: list[list[int]] = Field(default_factory=list)
    output_shapes: list[list[int]] = Field(default_factory=list)
    collapsed: bool = False
    children: list[IRNode] = Field(default_factory=list)
    source_ref: str | None = None


class IREdge(BaseModel):
    id: str
    source: str
    target: str
    tensor_shape: list[int] | None = None


class GraphIR(BaseModel):
    model_name: str
    input_shape: list[int]
    nodes: list[IRNode] = Field(default_factory=list)
    edges: list[IREdge] = Field(default_factory=list)
    # Optional diagnostics (tracer used, warnings). Not part of the graph itself.
    trace_info: dict[str, Any] = Field(default_factory=dict)


IRNode.model_rebuild()
