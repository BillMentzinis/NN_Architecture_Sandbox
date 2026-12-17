"""Phase 2: Code -> Graph engine.

Turns a user-submitted PyTorch ``nn.Module`` snippet into a :class:`GraphIR`.

Pipeline
--------
1. Compile + exec the snippet in an isolated namespace (filename ``<user_code>``
   so tracebacks and line references point into the snippet).
2. Instantiate ``class_name`` and run one forward pass under module hooks and a
   ``TorchFunctionMode`` recorder. This pass always runs: it captures the
   input/output shapes of *every* module (needed for container nodes) and it
   doubles as the fallback graph when ``torch.fx`` cannot trace the model.
   Devices are tried in order ``meta -> cuda (if available) -> cpu``. The meta
   device computes shapes without allocating memory or doing math, so it is the
   fastest option and handles models larger than VRAM. Real devices are only
   needed for data-dependent control flow (e.g. ``if x.sum() > 0``).
3. Try ``torch.fx`` symbolic tracing (a ``Tracer`` subclass whose leaf rule
   implements ``depth``) + ``ShapeProp``. If it fails (dynamic control flow,
   unsupported constructs), use the hook-recorded graph from step 2.
4. Fold the flat node list into a tree using each node's module scope.
"""

from __future__ import annotations

import linecache
import math
import re
import sys
import traceback
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Iterator

import torch
from torch import nn
from torch.fx import GraphModule, Node, Tracer
from torch.fx.passes.shape_prop import ShapeProp, TensorMetadata
from torch.overrides import TorchFunctionMode

from schemas.ir import GraphIR, IREdge, IRNode

USER_FILENAME = "<user_code>"
USER_MODULE_NAME = "nn_sandbox_user_code"
_LINE_RE = re.compile(r'File "<user_code>", line (\d+)')
_CONTAINER_TYPES = (nn.Sequential, nn.ModuleList, nn.ModuleDict)
# Above this many input elements, skip concrete (cuda/cpu) fallback devices.
MAX_CONCRETE_INPUT_NUMEL = 1 << 26


class CodeToGraphError(Exception):
    """User-facing failure. ``stage`` is one of syntax/load/instantiate/trace."""

    def __init__(self, stage: str, message: str, tb: str | None = None) -> None:
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.traceback = tb

    def to_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "error": self.message, "traceback": self.traceback}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def candidate_devices() -> list[str]:
    devices = ["meta"]
    if torch.cuda.is_available():
        devices.append("cuda")
    devices.append("cpu")
    return devices


def _format_user_traceback(exc: BaseException) -> str:
    """Traceback trimmed to frames inside the user's snippet (plus the raise site)."""
    te = traceback.TracebackException.from_exception(exc)
    if isinstance(exc, SyntaxError):  # the snippet location is in the message itself
        return "".join(te.format_exception_only())
    frames = [f for f in te.stack if f.filename == USER_FILENAME]
    if te.stack and (not frames or frames[-1] is not te.stack[-1]):
        frames.append(te.stack[-1])
    out = []
    if frames:
        out.append("Traceback (most recent call last):\n")
        out.extend(traceback.StackSummary.from_list(frames).format())
    out.extend(te.format_exception_only())
    return "".join(out)


def _iter_tensors(obj: Any, _depth: int = 0) -> Iterator[torch.Tensor]:
    if _depth > 8:
        return
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_tensors(item, _depth + 1)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _iter_tensors(item, _depth + 1)


def _shape(t: torch.Tensor) -> list[int]:
    return [int(d) for d in t.shape]


def _tensor_shapes(obj: Any) -> list[list[int]]:
    return [_shape(t) for t in _iter_tensors(obj)]


def _meta_shapes(tm: Any) -> list[list[int]]:
    """Flatten the (possibly nested) ``tensor_meta`` written by ShapeProp."""
    if tm is None:
        return []
    if isinstance(tm, TensorMetadata):  # NamedTuple: check before tuple
        return [[int(d) for d in tm.shape]]
    if isinstance(tm, (list, tuple)):
        return [s for item in tm for s in _meta_shapes(item)]
    if isinstance(tm, dict):
        return [s for item in tm.values() for s in _meta_shapes(item)]
    return []


def _jsonable(v: Any, _depth: int = 0) -> Any:
    if _depth > 6:
        return "..."
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    if isinstance(v, Node):
        return f"%{v.name}"
    if isinstance(v, torch.Tensor):
        return f"<tensor {_shape(v)}>"
    if isinstance(v, (list, tuple)):
        return [_jsonable(i, _depth + 1) for i in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(i, _depth + 1) for k, i in v.items()}
    if isinstance(v, (torch.dtype, torch.device, torch.memory_format, torch.layout)):
        return str(v)
    text = repr(v)
    return text if len(text) <= 80 else text[:77] + "..."


def _is_builtin(m: nn.Module) -> bool:
    mod = type(m).__module__ or ""
    return mod.startswith("torch.nn") or mod.startswith("torch.ao.nn")


_SIMPLE = (bool, int, float, str, type(None))


def _module_params(m: nn.Module) -> dict[str, Any]:
    params: dict[str, Any] = {"class": type(m).__name__}
    if _is_builtin(m) and not isinstance(m, _CONTAINER_TYPES):
        for key, val in vars(m).items():
            if key.startswith("_") or key == "training":
                continue
            if isinstance(val, _SIMPLE) or (
                isinstance(val, tuple) and all(isinstance(i, _SIMPLE) for i in val)
            ):
                params[key] = _jsonable(val)
    params["num_params"] = int(sum(p.numel() for p in m.parameters()))
    return params


def _safe_id(base: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]", "_", base).strip("_")
    return cleaned or "node"


def _func_label(func: Any) -> str:
    name = getattr(func, "__name__", None) or type(func).__name__
    if name == "__get__":  # property getter such as Tensor.T
        name = getattr(getattr(func, "__self__", None), "__name__", "attr")
    if name.startswith("__") and name.endswith("__"):
        name = name.strip("_")
    return name


def _func_qualname(func: Any) -> str:
    try:
        resolved = torch.overrides.resolve_name(func)
        if resolved:
            return resolved
    except Exception:
        pass
    mod = getattr(func, "__module__", None)
    name = getattr(func, "__qualname__", None) or _func_label(func)
    return f"{mod}.{name}" if mod else name


def _user_line_from_stack() -> int | None:
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_filename == USER_FILENAME:
            return frame.f_lineno
        frame = frame.f_back
    return None


def _user_line_from_trace(stack_trace: str | None) -> int | None:
    if not stack_trace:
        return None
    matches = _LINE_RE.findall(stack_trace)
    return int(matches[-1]) if matches else None


# --------------------------------------------------------------------------- #
# Module hierarchy / depth rule
# --------------------------------------------------------------------------- #


class _Hierarchy:
    """Decides which modules are leaves (opaque nodes) vs. expanded containers.

    A module is a leaf when it has no sub-modules, is a built-in ``torch.nn``
    layer (other than Sequential/ModuleList/ModuleDict), or sits at
    ``depth`` levels below the root. Everything else is expanded.
    """

    def __init__(self, model: nn.Module, depth: int) -> None:
        self.modules: dict[str, nn.Module] = dict(model.named_modules())
        self.depth = depth
        self.leaf: set[str] = set()
        self.expanded: set[str] = set()
        for qualname, module in self.modules.items():
            if not qualname:
                continue
            if self._is_leaf(qualname, module):
                self.leaf.add(qualname)
            else:
                self.expanded.add(qualname)

    def _is_leaf(self, qualname: str, module: nn.Module) -> bool:
        if not any(True for _ in module.children()):
            return True
        if _is_builtin(module) and not isinstance(module, _CONTAINER_TYPES):
            return True
        return qualname.count(".") + 1 >= self.depth

    def leaf_node_fields(self, qualname: str) -> tuple[str, str, dict[str, Any], bool]:
        """(label, node type, params, collapsed) for a leaf module."""
        module = self.modules[qualname]
        builtin = _is_builtin(module) and not isinstance(module, _CONTAINER_TYPES)
        node_type = "primitive" if builtin else "module"
        has_children = any(True for _ in module.children())
        collapsed = node_type == "module" and has_children
        return type(module).__name__, node_type, _module_params(module), collapsed


@dataclass
class _RawNode:
    """Flat node prior to folding into the IR tree."""

    id: str
    label: str
    type: str
    params: dict[str, Any]
    input_shapes: list[list[int]]
    output_shapes: list[list[int]]
    scope: tuple[str, ...]
    source_ref: str | None = None
    collapsed: bool = False
    # (producer id, tensor shape carried by the edge)
    inputs: list[tuple[str, list[int] | None]] = field(default_factory=list)


class _IdAllocator:
    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    def __call__(self, base: str) -> str:
        base = _safe_id(base)
        if base in ("input", "output"):
            base = f"{base}_node"
        n = self._counts.get(base, 0)
        self._counts[base] = n + 1
        return base if n == 0 else f"{base}_{n}"


# --------------------------------------------------------------------------- #
# Forward-hook tracer (always runs; fallback graph + per-module shapes)
# --------------------------------------------------------------------------- #


class _FunctionRecorder(TorchFunctionMode):
    def __init__(self, tracer: _HookTracer) -> None:
        super().__init__()
        self._tracer = tracer

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        self._tracer.on_function(func, args, kwargs, result)
        return result


class _HookTracer:
    def __init__(self, model: nn.Module, hier: _Hierarchy) -> None:
        self.model = model
        self.hier = hier
        self.nodes: list[_RawNode] = []
        self.module_shapes: dict[str, tuple[list[list[int]], list[list[int]]]] = {}
        self._producer: dict[int, str] = {}
        self._keepalive: list[torch.Tensor] = []  # keep ids from being reused
        self._scope: list[str] = []
        self._leaf_depth = 0
        self._stack: list[tuple[str, str, Any, list[list[int]]]] = []
        self._new_id = _IdAllocator()

    # -- dataflow bookkeeping ------------------------------------------------
    def _inputs_of(self, obj: Any) -> list[tuple[str, list[int] | None]]:
        seen: set[str] = set()
        inputs = []
        for t in _iter_tensors(obj):
            pid = self._producer.get(id(t))
            if pid is not None and pid not in seen:
                seen.add(pid)
                inputs.append((pid, _shape(t)))
        return inputs

    def _register_outputs(self, obj: Any, node_id: str) -> None:
        for t in _iter_tensors(obj):
            self._producer[id(t)] = node_id
            self._keepalive.append(t)

    # -- module hooks --------------------------------------------------------
    def _pre_hook(self, qualname: str, module, args, kwargs):
        if self._leaf_depth > 0:
            kind = "inner"
        elif qualname in self.hier.leaf:
            kind = "leaf"
            self._leaf_depth += 1
        elif qualname in self.hier.expanded:
            kind = "scope"
            self._scope.append(qualname)
        else:
            kind = "inner"
        self._stack.append((qualname, kind, (args, kwargs), _tensor_shapes((args, kwargs))))

    def _post_hook(self, qualname: str, module, args, kwargs, output):
        _, kind, call_inputs, in_shapes = self._stack.pop()
        self.module_shapes.setdefault(qualname, (in_shapes, _tensor_shapes(output)))
        if kind == "scope":
            self._scope.pop()
        elif kind == "leaf":
            self._leaf_depth -= 1
            label, node_type, params, collapsed = self.hier.leaf_node_fields(qualname)
            node = _RawNode(
                id=self._new_id(qualname),
                label=label,
                type=node_type,
                params=params,
                input_shapes=in_shapes,
                output_shapes=_tensor_shapes(output),
                scope=tuple(self._scope),
                source_ref=qualname,
                collapsed=collapsed,
                inputs=self._inputs_of(call_inputs),
            )
            self.nodes.append(node)
            self._register_outputs(output, node.id)

    # -- functional ops ------------------------------------------------------
    def on_function(self, func, args, kwargs, result) -> None:
        if self._leaf_depth > 0:
            return
        out_shapes = _tensor_shapes(result)
        if not out_shapes:
            return
        inputs = self._inputs_of((args, kwargs))
        if not inputs:  # constants / factories not fed by the input
            return
        line = _user_line_from_stack()
        label = _func_label(func)
        node = _RawNode(
            id=self._new_id(label),
            label=label,
            type="op",
            params={
                "op": _func_qualname(func),
                "args": _jsonable(list(args)),
                "kwargs": _jsonable(kwargs),
            },
            input_shapes=_tensor_shapes((args, kwargs)),
            output_shapes=out_shapes,
            scope=tuple(self._scope),
            source_ref=f"line:{line}" if line is not None else None,
            inputs=inputs,
        )
        self.nodes.append(node)
        self._register_outputs(result, node.id)

    # -- driver ----------------------------------------------------------------
    def run(self, x: torch.Tensor) -> None:
        handles = []
        for qualname, module in self.hier.modules.items():
            if not qualname:
                continue
            handles.append(
                module.register_forward_pre_hook(
                    partial(self._pre_hook, qualname), with_kwargs=True
                )
            )
            handles.append(
                module.register_forward_hook(partial(self._post_hook, qualname), with_kwargs=True)
            )
        try:
            self.nodes.append(_io_node("input", [], [_shape(x)]))
            self._register_outputs(x, "input")
            with _FunctionRecorder(self):
                out = self.model(x)
            out_node = _io_node("output", _tensor_shapes(out), [])
            out_node.inputs = self._inputs_of(out)
            self.nodes.append(out_node)
        finally:
            for h in handles:
                h.remove()


def _io_node(node_id: str, in_shapes: list[list[int]], out_shapes: list[list[int]]) -> _RawNode:
    return _RawNode(
        id=node_id,
        label=node_id,
        type="io",
        params={},
        input_shapes=in_shapes,
        output_shapes=out_shapes,
        scope=(),
    )


# --------------------------------------------------------------------------- #
# torch.fx tracer (preferred path)
# --------------------------------------------------------------------------- #


class _HierTracer(Tracer):
    def __init__(self, hier: _Hierarchy) -> None:
        super().__init__()
        self.hier = hier
        self.record_stack_traces = True

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return module_qualified_name in self.hier.leaf


def _trace_fx(model: nn.Module, hier: _Hierarchy, x: torch.Tensor) -> list[_RawNode]:
    tracer = _HierTracer(hier)
    graph = tracer.trace(model)
    gm = GraphModule(tracer.root, graph, type(model).__name__)
    ShapeProp(gm).propagate(x)

    new_id = _IdAllocator()
    kept: dict[Node, str] = {}
    shapes: dict[Node, list[list[int]]] = {}
    raws: list[_RawNode] = []
    seen_input = False

    def edges_into(n: Node) -> tuple[list[tuple[str, list[int] | None]], list[list[int]]]:
        inputs, in_shapes = [], []
        for p in n.all_input_nodes:
            if p not in kept:
                continue
            p_shapes = shapes[p]
            in_shapes.extend(p_shapes)
            inputs.append((kept[p], p_shapes[0] if len(p_shapes) == 1 else None))
        return inputs, in_shapes

    for n in graph.nodes:
        out_shapes = _meta_shapes(n.meta.get("tensor_meta"))
        if n.op == "placeholder":
            if not seen_input:
                seen_input = True
                kept[n], shapes[n] = "input", out_shapes
                raws.append(_io_node("input", [], out_shapes))
            continue
        if n.op == "output":
            inputs, in_shapes = edges_into(n)
            node = _io_node("output", in_shapes, [])
            node.inputs = inputs
            raws.append(node)
            continue
        if not out_shapes:
            continue  # shape/size arithmetic and other non-tensor values

        stack = n.meta.get("nn_module_stack") or {}
        scope = tuple(v[0] for v in stack.values() if v and v[0] in hier.expanded)
        inputs, in_shapes = edges_into(n)
        line = _user_line_from_trace(n.stack_trace)
        collapsed = False

        if n.op == "call_module":
            label, node_type, params, collapsed = hier.leaf_node_fields(str(n.target))
            source_ref: str | None = str(n.target)
        elif n.op == "call_function":
            label, node_type = _func_label(n.target), "op"
            params = {"op": _func_qualname(n.target), "args": _jsonable(n.args),
                      "kwargs": _jsonable(n.kwargs)}
            source_ref = f"line:{line}" if line is not None else None
        elif n.op == "call_method":
            label, node_type = str(n.target), "op"
            params = {"op": f"Tensor.{n.target}", "args": _jsonable(n.args),
                      "kwargs": _jsonable(n.kwargs)}
            source_ref = f"line:{line}" if line is not None else None
        else:  # get_attr: a parameter / buffer read directly in forward
            label, node_type = str(n.target), "op"
            params = {"op": "get_attr", "target": str(n.target)}
            source_ref = f"line:{line}" if line is not None else None

        node_id = new_id(n.name)
        kept[n], shapes[n] = node_id, out_shapes
        raws.append(
            _RawNode(
                id=node_id,
                label=label,
                type=node_type,
                params=params,
                input_shapes=in_shapes,
                output_shapes=out_shapes,
                scope=scope,
                source_ref=source_ref,
                collapsed=collapsed,
                inputs=inputs,
            )
        )
    return raws


# --------------------------------------------------------------------------- #
# Tree building
# --------------------------------------------------------------------------- #


def _build_ir(
    raws: list[_RawNode],
    hier: _Hierarchy,
    module_shapes: dict[str, tuple[list[list[int]], list[list[int]]]],
    model_name: str,
    input_shape: list[int],
    trace_info: dict[str, Any],
) -> GraphIR:
    top: list[IRNode] = []
    containers: dict[str, IRNode] = {}
    edges: list[IREdge] = []

    for raw in raws:
        siblings = top
        for qualname in raw.scope:
            container = containers.get(qualname)
            if container is None:
                module = hier.modules[qualname]
                in_shapes, out_shapes = module_shapes.get(qualname, ([], []))
                container = IRNode(
                    id=f"mod:{qualname}",
                    label=type(module).__name__,
                    type="module",
                    params=_module_params(module),
                    input_shapes=in_shapes,
                    output_shapes=out_shapes,
                    collapsed=False,
                    source_ref=qualname,
                )
                containers[qualname] = container
                siblings.append(container)
            siblings = container.children
        siblings.append(
            IRNode(
                id=raw.id,
                label=raw.label,
                type=raw.type,  # type: ignore[arg-type]
                params=raw.params,
                input_shapes=raw.input_shapes,
                output_shapes=raw.output_shapes,
                collapsed=raw.collapsed,
                source_ref=raw.source_ref,
            )
        )
        for src, shape in raw.inputs:
            edges.append(
                IREdge(
                    id=f"e{len(edges)}:{src}->{raw.id}",
                    source=src,
                    target=raw.id,
                    tensor_shape=shape,
                )
            )

    return GraphIR(
        model_name=model_name,
        input_shape=list(input_shape),
        nodes=top,
        edges=edges,
        trace_info=trace_info,
    )


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def _load_namespace(code: str) -> dict[str, Any]:
    linecache.cache[USER_FILENAME] = (len(code), None, code.splitlines(True), USER_FILENAME)
    try:
        compiled = compile(code, USER_FILENAME, "exec")
    except SyntaxError as exc:
        raise CodeToGraphError(
            "syntax", f"SyntaxError: {exc.msg} (line {exc.lineno})", _format_user_traceback(exc)
        ) from exc
    namespace: dict[str, Any] = {"__name__": USER_MODULE_NAME}
    try:
        exec(compiled, namespace)
    except (Exception, SystemExit) as exc:
        raise CodeToGraphError(
            "load", f"{type(exc).__name__}: {exc}", _format_user_traceback(exc)
        ) from exc
    return namespace


def _instantiate(cls: type[nn.Module], device: str) -> nn.Module:
    with torch.device(device):
        model = cls()
    return model.to(device).eval()


def code_to_graph(code: str, class_name: str, input_shape: list[int], depth: int = 2) -> GraphIR:
    namespace = _load_namespace(code)
    cls = namespace.get(class_name)
    if cls is None:
        defined = sorted(
            k for k, v in namespace.items() if isinstance(v, type) and issubclass(v, nn.Module)
        )
        raise CodeToGraphError(
            "load", f"Class '{class_name}' not found in snippet. nn.Module classes defined: {defined}"
        )
    if not (isinstance(cls, type) and issubclass(cls, nn.Module)):
        raise CodeToGraphError("load", f"'{class_name}' is not an nn.Module subclass")

    devices = candidate_devices()
    warnings: list[str] = []
    numel = math.prod(input_shape)
    if numel > MAX_CONCRETE_INPUT_NUMEL:
        devices = ["meta"]
        warnings.append(f"Input has {numel} elements; only the meta device was tried.")

    failure: tuple[str, BaseException] | None = None
    model = hier = hook = None
    device = devices[0]
    torch.manual_seed(0)
    with torch.no_grad():
        for device in devices:
            try:
                model = _instantiate(cls, device)
            except (Exception, SystemExit) as exc:
                failure = ("instantiate", exc)
                continue
            hier = _Hierarchy(model, depth)
            hook = _HookTracer(model, hier)
            try:
                hook.run(torch.randn(input_shape, device=device))
            except (Exception, SystemExit) as exc:
                failure = ("trace", exc)
                model = None
                continue
            break

        if model is None or hier is None or hook is None:
            assert failure is not None
            stage, exc = failure
            raise CodeToGraphError(
                stage, f"{type(exc).__name__}: {exc}", _format_user_traceback(exc)
            ) from exc
        if device != "meta":
            warnings.append(f"Meta-device execution failed; shapes computed on '{device}'.")

        try:
            raws = _trace_fx(model, hier, torch.randn(input_shape, device=device))
            method = "torch.fx"
        except Exception as exc:  # dynamic control flow etc.
            raws = hook.nodes
            method = "forward_hooks"
            first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            warnings.append(
                f"torch.fx symbolic tracing failed ({type(exc).__name__}: {first_line}); "
                "used forward-hook tracing instead."
            )

    trace_info = {"method": method, "device": device, "depth": depth, "warnings": warnings}
    return _build_ir(raws, hier, hook.module_shapes, class_name, input_shape, trace_info)
