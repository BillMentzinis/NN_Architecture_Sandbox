"""Phase 2: Code -> Graph engine.

Turns a user-submitted PyTorch ``nn.Module`` snippet into a :class:`GraphIR`.

Pipeline
--------
1. Compile + exec the snippet in an isolated namespace (filename ``<user_code>``
   so tracebacks and line references point into the snippet).
2. Instantiate ``class_name`` (recording every sub-module's constructor call) and
   run one forward pass under module hooks and a ``TorchFunctionMode`` recorder.
   This pass always runs: it captures the input/output shapes of *every* module
   (needed for container nodes) and doubles as the fallback graph when
   ``torch.fx`` cannot trace the model. Devices are tried in order
   ``meta -> cuda (if available) -> cpu``. The meta device computes shapes
   without allocating memory or doing math; real devices are only needed for
   data-dependent control flow (e.g. ``if x.sum() > 0``).
3. Try ``torch.fx`` symbolic tracing (a ``Tracer`` subclass whose leaf rule
   implements ``depth``) + shape propagation. If it fails, use the hook graph.
4. Fold the flat node list into a tree using each node's module scope.

Both tracers emit the same canonical form (see ``schemas/ir.py``): one edge per
tensor argument slot, normalized op names, and ``{"$input": path}`` slots in
``params["call"]``. ``tests/test_models.py`` checks that they agree.
"""

from __future__ import annotations

import inspect
import linecache
import math
import operator
import re
import sys
import traceback
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Iterator

import torch
from torch import nn
from torch.fx import GraphModule, Node, Proxy, Tracer
from torch.fx.passes.shape_prop import ShapeProp, TensorMetadata
from torch.overrides import TorchFunctionMode

from engines.ir_encoding import (
    NOT_HANDLED,
    USER_MODULE_NAME,
    canonical_call,
    capture_init,
    encode_call,
    encode_value,
    explicit_init,
    normalize_op,
    op_label,
    plain_value,
    py_path,
    raw_op_name,
)
from schemas.ir import GraphIR, IREdge, IRNode

USER_FILENAME = "<user_code>"
_LINE_RE = re.compile(r'File "<user_code>", line (\d+)')
_CONTAINER_TYPES = (nn.Sequential, nn.ModuleList, nn.ModuleDict)
# Above this many input elements, skip concrete (cuda/cpu) fallback devices.
MAX_CONCRETE_INPUT_NUMEL = 1 << 26


class CodeToGraphError(Exception):
    """User-facing failure.

    ``stage`` is one of syntax / load / instantiate / trace (raised here) or
    timeout / crash / internal (raised by the sandbox worker supervisor).
    """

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


def _is_builtin(m: nn.Module) -> bool:
    mod = type(m).__module__ or ""
    return mod.startswith("torch.nn") or mod.startswith("torch.ao.nn")


_SIMPLE = (bool, int, float, str, type(None))


def _module_params(m: nn.Module, module_names: dict[int, str]) -> dict[str, Any]:
    """Canonical params for module / primitive nodes (``call`` is added per call site)."""
    init = explicit_init(m)
    attrs: dict[str, Any] = {}
    if _is_builtin(m) and not isinstance(m, _CONTAINER_TYPES):
        for key, val in vars(m).items():
            if key.startswith("_") or key == "training":
                continue
            if isinstance(val, _SIMPLE) or (
                isinstance(val, tuple) and all(isinstance(i, _SIMPLE) for i in val)
            ):
                attrs[key] = plain_value(val)
        if "bias" in m._parameters:  # bias is a tensor attribute; expose whether it exists
            attrs["bias"] = m._parameters["bias"] is not None
    return {
        "class": type(m).__name__,
        "class_path": py_path(type(m)),
        "init": None if init is None else encode_call(init[0], init[1], module_names=module_names),
        "attrs": attrs,
        "num_params": int(sum(p.numel() for p in m.parameters())),
    }


def _safe_id(base: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]", "_", base).strip("_")
    return cleaned or "node"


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


def _is_tensor(a: Any) -> bool:
    return isinstance(a, torch.Tensor)


def _line_ref(line: int | None) -> str | None:
    return f"line:{line}" if line is not None else None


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
        self.names: dict[int, str] = {id(m): q for q, m in self.modules.items() if q}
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

    def params(self, qualname: str) -> dict[str, Any]:
        return _module_params(self.modules[qualname], self.names)

    def leaf_kind(self, qualname: str) -> tuple[str, str, bool]:
        """(label, node type, collapsed) for a leaf module."""
        module = self.modules[qualname]
        builtin = _is_builtin(module) and not isinstance(module, _CONTAINER_TYPES)
        node_type = "primitive" if builtin else "module"
        collapsed = node_type == "module" and any(True for _ in module.children())
        return type(module).__name__, node_type, collapsed


@dataclass(frozen=True)
class _In:
    """One tensor argument slot of a node, fed by output ``out`` of node ``src``."""

    src: str
    out: int
    arg: str
    shape: list[int] | None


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
    inputs: list[_In] = field(default_factory=list)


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


def _io_node(node_id: str, in_shapes: list[list[int]], out_shapes: list[list[int]]) -> _RawNode:
    return _RawNode(
        id=node_id, label=node_id, type="io", params={},
        input_shapes=in_shapes, output_shapes=out_shapes, scope=(),
    )


def _prepare_op(
    func: Any, args: tuple, kwargs: dict[str, Any], is_tensor: Callable[[Any], bool]
) -> tuple[str, tuple, dict[str, Any]]:
    """Canonicalize against the signature first (original arg order), then normalize the name."""
    args, kwargs = canonical_call(func, args, kwargs)
    return normalize_op(raw_op_name(func), args, kwargs, is_tensor)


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


@dataclass
class _PendingFactory:
    """A tensor created without traced inputs (``torch.zeros``); materialized on first use."""

    label: str
    params: dict[str, Any]
    scope: tuple[str, ...]
    source_ref: str | None
    result: Any


class _HookTracer:
    def __init__(self, model: nn.Module, hier: _Hierarchy) -> None:
        self.model = model
        self.hier = hier
        self.nodes: list[_RawNode] = []
        self.module_shapes: dict[str, tuple[list[list[int]], list[list[int]]]] = {}
        self._producer: dict[int, tuple[str, int]] = {}
        self._pending: dict[int, _PendingFactory] = {}
        self._params: dict[int, str] = {
            id(t): name
            for name, t in [*model.named_parameters(), *model.named_buffers()]
        }
        self._keepalive: list[Any] = []  # keep ids from being reused
        self._scope: list[str] = []
        self._leaf_depth = 0
        self._stack: list[tuple[str, str, dict[str, Any] | None, list[_In], list[list[int]]]] = []
        self._new_id = _IdAllocator()

    # -- dataflow bookkeeping ------------------------------------------------
    def _register_outputs(self, obj: Any, node_id: str) -> None:
        for index, t in enumerate(_iter_tensors(obj)):
            self._producer[id(t)] = (node_id, index)
            self._keepalive.append(t)

    def _source_of(self, t: torch.Tensor) -> tuple[str, int] | None:
        key = id(t)
        if key in self._producer:
            return self._producer[key]
        if key in self._pending:
            p = self._pending.pop(key)
            node = _RawNode(
                id=self._new_id(p.label), label=p.label, type="op", params=p.params,
                input_shapes=[], output_shapes=_tensor_shapes(p.result),
                scope=p.scope, source_ref=p.source_ref,
            )
            self.nodes.append(node)
            self._register_outputs(p.result, node.id)
            return self._producer.get(key)
        if key in self._params:  # parameter / buffer read directly in forward
            target = self._params[key]
            node = _RawNode(
                id=self._new_id(target), label=target, type="op",
                params={"op": "get_attr", "target": target},
                input_shapes=[], output_shapes=[_shape(t)], scope=tuple(self._scope),
                source_ref=_line_ref(_user_line_from_stack()),
            )
            self.nodes.append(node)
            self._register_outputs(t, node.id)
            return self._producer[key]
        return None

    def _encode(self, args: tuple, kwargs: dict[str, Any]) -> tuple[dict[str, Any], list[_In]]:
        inputs: list[_In] = []

        def resolve(v: Any, path: str) -> Any:
            if isinstance(v, torch.Tensor):
                src = self._source_of(v)
                if src is not None:
                    inputs.append(_In(src[0], src[1], path, _shape(v)))
                    return {"$input": path}
            return NOT_HANDLED

        return encode_call(args, kwargs, resolve, self.hier.names), inputs

    # -- module hooks --------------------------------------------------------
    def _pre_hook(self, qualname: str, module, args, kwargs):
        call, inputs = None, []
        if self._leaf_depth > 0:
            kind = "inner"
        elif qualname in self.hier.leaf:
            kind = "leaf"
            call, inputs = self._encode(args, kwargs)
            self._leaf_depth += 1
        elif qualname in self.hier.expanded:
            kind = "scope"
            self._scope.append(qualname)
        else:
            kind = "inner"
        self._stack.append((qualname, kind, call, inputs, _tensor_shapes((args, kwargs))))

    def _post_hook(self, qualname: str, module, args, kwargs, output):
        _, kind, call, inputs, in_shapes = self._stack.pop()
        self.module_shapes.setdefault(qualname, (in_shapes, _tensor_shapes(output)))
        if kind == "scope":
            self._scope.pop()
        elif kind == "leaf":
            self._leaf_depth -= 1
            label, node_type, collapsed = self.hier.leaf_kind(qualname)
            node = _RawNode(
                id=self._new_id(qualname), label=label, type=node_type,
                params={**self.hier.params(qualname), "call": call},
                input_shapes=[i.shape for i in inputs if i.shape is not None],
                output_shapes=_tensor_shapes(output), scope=tuple(self._scope),
                source_ref=qualname, collapsed=collapsed, inputs=inputs,
            )
            self.nodes.append(node)
            self._register_outputs(output, node.id)

    # -- functional ops ------------------------------------------------------
    def on_function(self, func, args, kwargs, result) -> None:
        if self._leaf_depth > 0 or not any(True for _ in _iter_tensors(result)):
            return
        if getattr(func, "__name__", None) == "__get__":  # property such as Tensor.T
            prop = getattr(getattr(func, "__self__", None), "__name__", "attr")
            op, args, kwargs = "builtins.getattr", (args[0], prop), {}
        else:
            op, args, kwargs = _prepare_op(func, args, kwargs, _is_tensor)
        call, inputs = self._encode(args, kwargs)
        label = op_label(op, args)
        params = {"op": op, "call": call}
        line_ref = _line_ref(_user_line_from_stack())
        if not inputs:
            pending = _PendingFactory(label, params, tuple(self._scope), line_ref, result)
            for t in _iter_tensors(result):
                self._pending[id(t)] = pending
                self._keepalive.append(t)
            return
        node = _RawNode(
            id=self._new_id(label), label=label, type="op", params=params,
            input_shapes=[i.shape for i in inputs if i.shape is not None],
            output_shapes=_tensor_shapes(result), scope=tuple(self._scope),
            source_ref=line_ref, inputs=inputs,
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
                module.register_forward_pre_hook(partial(self._pre_hook, qualname), with_kwargs=True)
            )
            handles.append(
                module.register_forward_hook(partial(self._post_hook, qualname), with_kwargs=True)
            )
        try:
            self.nodes.append(_io_node("input", [], [_shape(x)]))
            self._register_outputs(x, "input")
            with _FunctionRecorder(self):
                out = self.model(x)
            call, inputs = self._encode((out,), {})
            node = _io_node("output", [i.shape for i in inputs if i.shape is not None], [])
            node.params = {"call": call}
            node.inputs = inputs
            self.nodes.append(node)
        finally:
            for h in handles:
                h.remove()


# --------------------------------------------------------------------------- #
# torch.fx tracer (preferred path)
# --------------------------------------------------------------------------- #


_TENSOR_PROPERTIES = frozenset(
    k for k in dir(torch.Tensor)
    if not k.startswith("_") and inspect.isdatadescriptor(getattr(torch.Tensor, k, None))
)


class _EagerPropertyProxy(Proxy):
    """fx creates attribute nodes lazily (possibly outside the user's frame, losing the
    source line). Materialize tensor properties such as ``x.T`` immediately."""

    def __getattr__(self, k: str) -> Any:
        attr = super().__getattr__(k)
        if k in _TENSOR_PROPERTIES:
            attr.node  # noqa: B018 - creating the node is the point
        return attr


class _HierTracer(Tracer):
    def __init__(self, hier: _Hierarchy) -> None:
        super().__init__()
        self.hier = hier
        self.record_stack_traces = True

    def proxy(self, node: Node) -> Proxy:
        return _EagerPropertyProxy(node, self)

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return module_qualified_name in self.hier.leaf


class _ShapeAndValueProp(ShapeProp):
    """ShapeProp that also keeps tensor-free results (``x.size(0)``, ``x.shape``).

    Those values are substituted as constants, which is exactly what the hook
    tracer sees, so both tracers agree on e.g. ``view(x, 2, -1)``.
    """

    def run_node(self, n: Node) -> Any:
        result = super().run_node(n)
        if not any(True for _ in _iter_tensors(result)):
            n.meta["concrete"] = result
        return result


@dataclass(frozen=True)
class _Ref:
    """What an fx Node stands for in the IR: a tensor output, or a tuple of them."""

    src: str
    offset: int  # flat index of the first tensor in ``src``'s outputs
    meta: Any  # TensorMetadata for a tensor; tuple/list structure otherwise

    @property
    def is_tensor(self) -> bool:
        return isinstance(self.meta, TensorMetadata)


def _trace_fx(model: nn.Module, hier: _Hierarchy, x: torch.Tensor) -> list[_RawNode]:
    tracer = _HierTracer(hier)
    graph = tracer.trace(model)
    gm = GraphModule(tracer.root, graph, type(model).__name__)
    _ShapeAndValueProp(gm).propagate(x)

    new_id = _IdAllocator()
    refs: dict[Node, _Ref] = {}
    raws: list[_RawNode] = []
    seen_input = False

    def is_tensor_node(a: Any) -> bool:
        return isinstance(a, Node) and a in refs and refs[a].is_tensor

    def encode(args: tuple, kwargs: dict[str, Any]) -> tuple[dict[str, Any], list[_In]]:
        inputs: list[_In] = []

        def expand(ref_src: str, offset: int, meta: Any, path: str) -> tuple[Any, int]:
            """Encode a (possibly nested) tuple-valued ref as slots; returns (encoded, used)."""
            if isinstance(meta, TensorMetadata):
                inputs.append(_In(ref_src, offset, path, [int(d) for d in meta.shape]))
                return {"$input": path}, 1
            items, used = [], 0
            for i, sub in enumerate(meta if isinstance(meta, (list, tuple)) else []):
                enc, n = expand(ref_src, offset + used, sub, f"{path}.{i}")
                items.append(enc)
                used += n
            return ({"$tuple": items} if isinstance(meta, tuple) else items), used

        def resolve(v: Any, path: str) -> Any:
            if not isinstance(v, Node):
                return NOT_HANDLED
            ref = refs.get(v)
            if ref is not None:
                return expand(ref.src, ref.offset, ref.meta, path)[0]
            if "concrete" in v.meta:
                return encode_value(v.meta["concrete"], path, None, hier.names)
            return {"$repr": f"%{v.name}"}

        return encode_call(args, kwargs, resolve, hier.names), inputs

    for n in graph.nodes:
        tm = n.meta.get("tensor_meta")
        out_shapes = _meta_shapes(tm)
        if n.op == "placeholder":
            if not seen_input and out_shapes:
                seen_input = True
                refs[n] = _Ref("input", 0, tm)
                raws.append(_io_node("input", [], out_shapes))
            continue
        if n.op == "output":
            call, inputs = encode(n.args, {})
            node = _io_node("output", [i.shape for i in inputs if i.shape is not None], [])
            node.params = {"call": call}
            node.inputs = inputs
            raws.append(node)
            continue
        if not out_shapes:
            continue  # tensor-free value; consumers inline it via meta["concrete"]

        # Unpacking a tuple output (``out, (h, c) = self.lstm(x)``) is an alias, not a node.
        if (
            n.op == "call_function"
            and n.target is operator.getitem
            and isinstance(n.args[0], Node)
            and n.args[0] in refs
            and not refs[n.args[0]].is_tensor
            and isinstance(n.args[1], int)
        ):
            parent = refs[n.args[0]]
            items = list(parent.meta)
            index = n.args[1] % len(items)
            offset = parent.offset + sum(len(_meta_shapes(s)) for s in items[:index])
            refs[n] = _Ref(parent.src, offset, items[index])
            continue

        stack = n.meta.get("nn_module_stack") or {}
        scope = tuple(v[0] for v in stack.values() if v and v[0] in hier.expanded)
        line_ref = _line_ref(_user_line_from_trace(n.stack_trace))
        collapsed = False

        if n.op == "call_module":
            target = str(n.target)
            label, node_type, collapsed = hier.leaf_kind(target)
            call, inputs = encode(n.args, dict(n.kwargs))
            params = {**hier.params(target), "call": call}
            source_ref: str | None = target
        elif n.op in ("call_function", "call_method"):
            if n.op == "call_function":
                op, args, kwargs = _prepare_op(n.target, n.args, dict(n.kwargs), is_tensor_node)
            else:
                op, args, kwargs = normalize_op(
                    f"Tensor.{n.target}", n.args, dict(n.kwargs), is_tensor_node
                )
            call, inputs = encode(args, kwargs)
            label, node_type = op_label(op, args), "op"
            params = {"op": op, "call": call}
            source_ref = line_ref
        else:  # get_attr: a parameter / buffer read directly in forward
            label, node_type, inputs = str(n.target), "op", []
            params = {"op": "get_attr", "target": str(n.target)}
            source_ref = line_ref

        node_id = new_id(n.name)
        refs[n] = _Ref(node_id, 0, tm)
        raws.append(
            _RawNode(
                id=node_id, label=label, type=node_type, params=params,
                input_shapes=[i.shape for i in inputs if i.shape is not None],
                output_shapes=out_shapes, scope=scope, source_ref=source_ref,
                collapsed=collapsed, inputs=inputs,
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
    outputs_by_id = {raw.id: raw.output_shapes for raw in raws}

    for raw in raws:
        siblings = top
        for qualname in raw.scope:
            container = containers.get(qualname)
            if container is None:
                in_shapes, out_shapes = module_shapes.get(qualname, ([], []))
                container = IRNode(
                    id=f"mod:{qualname}",
                    label=type(hier.modules[qualname]).__name__,
                    type="module",
                    params=hier.params(qualname),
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
        for slot in raw.inputs:
            src_outputs = outputs_by_id.get(slot.src, [])
            edges.append(
                IREdge(
                    id=f"e{len(edges)}:{slot.src}->{raw.id}",
                    source=slot.src,
                    target=raw.id,
                    source_output=slot.out,
                    target_arg=slot.arg,
                    tensor_shape=src_outputs[slot.out] if slot.out < len(src_outputs) else None,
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
    with torch.device(device), capture_init():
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
