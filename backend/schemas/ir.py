"""Unified JSON Graph IR.

This module is the single source of truth for the graph exchange format. The
TypeScript mirror lives in ``frontend/src/types/ir.ts`` and must be kept in sync.

Structure
---------
* ``nodes`` is a tree: top-level nodes live in ``GraphIR.nodes``; expanded
  sub-modules carry their internals in ``IRNode.children``.
* ``edges`` is a flat list over the *whole* tree. Edge endpoints are always the
  ids of leaf nodes (``io`` / ``primitive`` / ``op`` / depth-limited ``module``),
  never of an expanded container. A UI that collapses a container re-routes the
  edges to that container itself.
* There is one edge per tensor argument slot: ``x * x`` has two edges from the
  same source (``target_arg`` ``"0"`` and ``"1"``).
* ``source_output`` indexes the source's ``output_shapes`` (tensor outputs
  flattened in order, e.g. ``nn.LSTM`` -> ``[out, h, c]``); ``tensor_shape`` is
  always ``source.output_shapes[source_output]``.
* ``target_arg`` is a path into the target's call arguments: the first segment
  is a positional index or keyword name, later segments index into nested
  lists / tuples / dicts (``"0"``, ``"0.1"`` for ``torch.cat([a, b])``,
  ``"weight"``). For the ``output`` node the path starts at ``"0"``.
* Inputs: one ``io`` node per forward argument (ids ``input``, ``input_1``, ...; label =
  parameter name; ``params = {name, index, dtype}``), described by ``GraphIR.inputs``.
* ``source_ref`` is the module's qualified name (e.g. ``"features.0"``) for
  ``module`` / ``primitive`` nodes, and ``"line:<n>"`` (line in the submitted
  snippet) for ``op`` nodes when it can be determined.

``params`` layout
-----------------
* ``module`` / ``primitive``: ``{class, class_path, init, attrs, num_params, call}``.
  ``class_path`` is ``"torch.nn.Conv2d"`` or ``"__user__.ResidualBlock"`` for
  classes defined in the snippet. ``init`` is the constructor call as written
  (``{"args": [...], "kwargs": {...}}``: required parameters positional,
  defaulted ones only when non-default), or ``null`` if it was not captured.
  ``attrs`` is display-only (resolved hyperparameters). ``call`` is the forward
  call at this site; expanded containers have no ``call``.
* ``op``: ``{op, call}`` where ``op`` is canonical: ``"torch.flatten"``,
  ``"torch.nn.functional.softmax"``, ``"Tensor.view"`` (methods),
  ``"operator.add"`` (Python operators; ``2 - x`` is ``operator.sub(2, x)``),
  ``"builtins.getattr"`` (tensor properties such as ``x.T``).
  Parameters / buffers read in ``forward`` are ``{op: "get_attr", target}``.
* ``output`` io node: ``{call: {args: [<returned value>], kwargs: {}}}``.
* ``modules[""]["init"]`` is the root constructor call in the same ``{args, kwargs}`` form.
* Nodes whose result is not a single tensor (``nn.LSTM`` -> ``(out, (h, c))``, ``chunk``,
  dict outputs) have ``params["outputs"]``: the result structure with ``{"$output": k}``
  leaves, ``k`` indexing ``output_shapes`` / ``IREdge.source_output``.

``GraphIR.modules``
-------------------
Every module of the traced model by qualified name (``""`` is the root):
``{class_path, init, attached?, seq?}``; ``attached`` marks a module assigned after its
parent was constructed (``self.net = resnet18(); self.net.fc = nn.Linear(512, 10)``), with
``seq`` giving creation order. The root entry also has ``tensors``: its own parameters and
buffers ``{name: {shape, dtype, kind, requires_grad | persistent}}``. ``GraphIR.source`` is
the traced snippet (needed to regenerate code that uses classes defined in it).

Mutation
--------
In-place arithmetic (``x += y``, ``x.add_(y)``) is recorded as its out-of-place op
(``operator.add``): the dataflow is identical, and torch.fx cannot tell ``+=`` from ``+``.
Indexed assignment ``y[i] = v`` is an ``operator.setitem`` op with call
``[y, i, v]``; its single output is the mutated ``y``, and every later use of ``y`` is
fed from that node.

Value encoding inside ``init`` / ``call``
-----------------------------------------
JSON scalars, lists and string-keyed dicts are themselves. Everything else:
``{"$input": path}`` tensor slot (filled by the edge whose ``target_arg`` is
``path``), ``{"$tuple": [...]}``, ``{"$slice": [start, stop, step]}``,
``{"$ellipsis": true}``, ``{"$py": "torch.float32"}`` (dotted path to a dtype,
class, function or enum member), ``{"$device": "cpu"}``, ``{"$module": "stem.0"}``
(reference to a sub-module by qualified name), ``{"$new": {class_path, init}}`` (a module
built but not registered, e.g. the layer ``nn.TransformerEncoder`` copies),
``{"$partial": {func, args, kwargs}}``, ``{"$object": {class, state}}`` (a plain object
rebuilt from its ``__dict__``), ``{"$ordered": [[key, value], ...]}`` (``OrderedDict``),
``{"$float": "inf"}``, and ``{"$repr": "..."}`` for values that cannot be reproduced.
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
    source_output: int = 0
    target_arg: str | None = None
    tensor_shape: list[int] | None = None


class GraphInput(BaseModel):
    """One forward argument of the traced model."""

    name: str
    shape: list[int]
    dtype: str = "float32"


class GraphIR(BaseModel):
    model_name: str
    inputs: list[GraphInput]
    source: str | None = None
    modules: dict[str, dict[str, Any]] = Field(default_factory=dict)
    nodes: list[IRNode] = Field(default_factory=list)
    edges: list[IREdge] = Field(default_factory=list)
    # Optional diagnostics (tracer used, warnings). Not part of the graph itself.
    trace_info: dict[str, Any] = Field(default_factory=dict)


IRNode.model_rebuild()
