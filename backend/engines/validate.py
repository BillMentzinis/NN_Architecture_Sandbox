"""Phase 3: shape validation of a GraphIR.

The graph is turned into instrumented code (``graph_to_code(..., instrument=True)``), in
which every forward statement runs through ``_nn_rec(node_id, deps, thunk)``. Executing
that code on meta tensors (falling back to cuda / cpu like the tracer) yields the shape of
every node, and an exception becomes an error on the node that raised it. Nodes whose
inputs failed are skipped rather than reported, so one bad layer yields one error.

This executes code derived from the user's snippet, so it runs in the sandbox worker.
"""

from __future__ import annotations

import linecache
import math
import traceback
from typing import Any

import torch

from engines.code_to_graph import (
    MAX_CONCRETE_INPUT_NUMEL,
    InputSpec,
    _make_input,
    _tensor_shapes,
    candidate_devices,
)
from engines.graph_to_code import CodegenError, CodegenResult, graph_to_code
from schemas.ir import GraphIR

GENERATED_FILENAME = "<generated>"
_FAILED = object()


class _Recorder:
    def __init__(self) -> None:
        self.shapes: dict[str, list[list[int]]] = {}
        self.errors: list[dict[str, Any]] = []

    def __call__(self, node_id: str, deps: tuple, thunk) -> Any:
        if any(d is _FAILED for d in deps):
            return _FAILED  # an input already failed; don't report a second error
        try:
            value = thunk()
        except Exception as exc:
            self.errors.append({"node_id": node_id, "message": f"{type(exc).__name__}: {exc}"})
            return _FAILED
        self.shapes[node_id] = _tensor_shapes(value)
        return value


def _blame(exc: BaseException, gen: CodegenResult) -> str | None:
    """Node id (or "module:<q>") of the deepest generated line in the traceback."""
    tag = None
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename == GENERATED_FILENAME and frame.lineno in gen.line_map:
            tag = gen.line_map[frame.lineno]
    return tag


def _run(gen: CodegenResult, specs: list[InputSpec], device: str, module_nodes: dict[str, str]) -> dict[str, Any]:
    linecache.cache[GENERATED_FILENAME] = (len(gen.code), None, gen.code.splitlines(True), GENERATED_FILENAME)
    recorder = _Recorder()
    namespace: dict[str, Any] = {"__name__": "nn_sandbox_generated", "_nn_rec": recorder}
    try:
        exec(compile(gen.code, GENERATED_FILENAME, "exec"), namespace)
    except Exception as exc:
        return {"device": device, "shapes": {}, "errors": [
            {"node_id": None, "message": f"Generated code failed to load: {type(exc).__name__}: {exc}"}
        ]}
    torch.manual_seed(0)
    try:
        with torch.no_grad(), torch.device(device):
            model = namespace[gen.class_name]()
        model = model.to(device).eval()
    except Exception as exc:
        tag = _blame(exc, gen) or ""
        module = tag.removeprefix("module:") if tag.startswith("module:") else None
        where = f"Building module '{module}' failed" if module else "Building the model failed"
        return {"device": device, "shapes": {}, "errors": [
            {"node_id": module_nodes.get(module or ""), "message": f"{where}: {type(exc).__name__}: {exc}"}
        ]}
    inputs = [_make_input(s, device) for s in specs]
    try:
        with torch.no_grad():
            model(*inputs)
    except Exception as exc:  # outside any recorded statement (e.g. the return)
        recorder.errors.append({"node_id": _blame(exc, gen), "message": f"{type(exc).__name__}: {exc}"})
    return {"device": device, "shapes": recorder.shapes, "errors": recorder.errors}


def validate_graph(graph: GraphIR | dict[str, Any]) -> dict[str, Any]:
    if not isinstance(graph, GraphIR):
        graph = GraphIR.model_validate(graph)
    result: dict[str, Any] = {"valid": False, "device": None, "errors": [], "shapes": {}, "mismatches": []}
    try:
        gen = graph_to_code(graph, instrument=True)
    except CodegenError as exc:
        result["errors"] = [{"node_id": exc.node_id, "message": exc.message}]
        return result

    leaves = {}

    def walk(nodes):
        for n in nodes:
            if n.children:
                walk(n.children)
            else:
                leaves[n.id] = n

    walk(graph.nodes)
    module_nodes = {n.source_ref: n.id for n in leaves.values() if n.type in ("module", "primitive") and n.source_ref}
    specs = [InputSpec(i.shape, i.dtype, i.name) for i in graph.inputs]
    devices = candidate_devices()
    if sum(math.prod(s.shape) for s in specs) > MAX_CONCRETE_INPUT_NUMEL:
        devices = ["meta"]

    attempt: dict[str, Any] = {}
    for device in devices:  # meta first; real devices only if meta cannot run something
        attempt = _run(gen, specs, device, module_nodes)
        if not attempt["errors"]:
            break

    result["device"] = attempt["device"]
    result["errors"] = attempt["errors"]
    result["shapes"] = attempt["shapes"]
    for node_id, shapes in attempt["shapes"].items():
        node = leaves.get(node_id)
        if node is not None and node.output_shapes and shapes != node.output_shapes:
            result["mismatches"].append({"node_id": node_id, "expected": node.output_shapes, "actual": shapes})
    result["valid"] = not result["errors"] and not result["mismatches"]
    return result
