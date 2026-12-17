"""Lossless JSON encoding of call / constructor arguments, plus op-name normalization.

Both tracers (torch.fx and forward hooks) funnel through these helpers so that the
same model produces the same IR regardless of which tracer succeeded. The value
encoding is documented in ``schemas/ir.py``.
"""

from __future__ import annotations

import contextvars
import enum
import functools
import inspect
import itertools
import math
import re
import sys
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import torch
from torch import nn
from torch.overrides import resolve_name

USER_MODULE_NAME = "nn_sandbox_user_code"
INIT_ATTR = "_sandbox_init"
# [start, end] counters of the outermost __init__ call, to detect modules attached later.
SPAN_ATTR = "_sandbox_span"

# Sentinel returned by a resolver when it does not handle a value.
NOT_HANDLED = object()
Resolver = Callable[[Any, str], Any]
_ADDRESS_RE = re.compile(r" at 0x[0-9a-fA-F]+")
# Device type used while tracing. A device of that type inside a traced call (e.g.
# ``torch.zeros(n, device=x.device)``) means "the inputs' device", not a literal.
TRACE_DEVICE: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace_device", default=None)


# --------------------------------------------------------------------------- #
# Value encoding
# --------------------------------------------------------------------------- #


def py_path(obj: Any) -> str:
    """Dotted Python path for a class or function (public torch aliases preferred)."""
    if isinstance(obj, type):
        if obj.__module__ == USER_MODULE_NAME:
            return f"__user__.{obj.__qualname__}"
        if obj.__module__.startswith("torch.nn") and getattr(nn, obj.__name__, None) is obj:
            return f"torch.nn.{obj.__name__}"
        return f"{obj.__module__}.{obj.__qualname__}"
    try:
        resolved = resolve_name(obj)
        if resolved:
            return resolved
    except Exception:
        pass
    module = getattr(obj, "__module__", None)
    if module == USER_MODULE_NAME:
        module = "__user__"
    name = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None) or repr(obj)
    return f"{module}.{name}" if module else name


def _join(path: str, segment: Any) -> str:
    return f"{path}.{segment}" if path else str(segment)


def encode_value(
    v: Any,
    path: str = "",
    resolve: Resolver | None = None,
    module_names: dict[int, str] | None = None,
    _depth: int = 0,
) -> Any:
    """Encode ``v`` as JSON. ``resolve(v, path)`` may claim a value (e.g. a tensor slot)."""
    if _depth > 12:
        return {"$repr": "..."}
    if resolve is not None:
        claimed = resolve(v, path)
        if claimed is not NOT_HANDLED:
            return claimed

    def rec(item: Any, seg: Any) -> Any:
        return encode_value(item, _join(path, seg), resolve, module_names, _depth + 1)

    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else {"$float": str(v)}
    if isinstance(v, torch.Tensor):
        return {"$repr": f"tensor{[int(d) for d in v.shape]}"}
    if isinstance(v, nn.Module):
        name = (module_names or {}).get(id(v))
        if name:
            return {"$module": name}
        init = explicit_init(v)
        if init is not None:  # built here but not registered (TransformerEncoder deep-copies it)
            return {
                "$new": {
                    "class_path": py_path(type(v)),
                    "init": {
                        "args": [rec(a, f"init.{i}") for i, a in enumerate(init[0])],
                        "kwargs": {k: rec(a, f"init.{k}") for k, a in init[1].items()},
                    },
                }
            }
        return {"$repr": f"{type(v).__name__}(...)"}
    if isinstance(v, tuple):
        return {"$tuple": [rec(item, i) for i, item in enumerate(v)]}
    if isinstance(v, list):
        return [rec(item, i) for i, item in enumerate(v)]
    if isinstance(v, OrderedDict):  # nn.Sequential(OrderedDict(...)) needs the exact type
        return {"$ordered": [[rec(k, "key"), rec(item, k)] for k, item in v.items()]}
    if isinstance(v, dict) and all(isinstance(k, str) for k in v):
        return {k: rec(item, k) for k, item in v.items()}
    if isinstance(v, slice):
        return {"$slice": [rec(v.start, "start"), rec(v.stop, "stop"), rec(v.step, "step")]}
    if v is Ellipsis:
        return {"$ellipsis": True}
    if isinstance(v, (torch.dtype, torch.memory_format, torch.layout)):
        return {"$py": str(v)}
    if isinstance(v, torch.device):
        if TRACE_DEVICE.get() == v.type:
            return {"$input_device": True}
        return {"$device": str(v)}
    if isinstance(v, enum.Enum):
        return {"$py": f"{py_path(type(v))}.{v.name}"}
    if isinstance(v, functools.partial):  # e.g. norm_layer=partial(nn.LayerNorm, eps=1e-6)
        return {
            "$partial": {
                "func": rec(v.func, "func"),
                "args": [rec(a, i) for i, a in enumerate(v.args)],
                "kwargs": {k: rec(a, k) for k, a in v.keywords.items()},
            }
        }
    if isinstance(v, type) or inspect.isroutine(v):
        return {"$py": py_path(v)}
    state = getattr(v, "__dict__", None)
    if isinstance(state, dict) and all(isinstance(k, str) for k in state):
        # Plain config objects (torchvision InvertedResidualConfig): rebuilt from their state.
        encoded = {k: rec(item, k) for k, item in state.items()}
        if not _contains_repr(encoded):
            return {"$object": {"class": py_path(type(v)), "state": encoded}}
    text = _ADDRESS_RE.sub("", repr(v))  # default reprs embed memory addresses
    return {"$repr": text if len(text) <= 80 else text[:77] + "..."}


def _contains_repr(value: Any) -> bool:
    if isinstance(value, dict):
        return "$repr" in value or any(_contains_repr(v) for v in value.values())
    if isinstance(value, list):
        return any(_contains_repr(v) for v in value)
    return False


def encode_call(
    args: tuple | list,
    kwargs: dict[str, Any],
    resolve: Resolver | None = None,
    module_names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """``{"args": [...], "kwargs": {...}}``; paths are ``"<i>"`` / ``"<kwarg>"`` at the top level."""
    return {
        "args": [encode_value(a, str(i), resolve, module_names) for i, a in enumerate(args)],
        "kwargs": {k: encode_value(v, k, resolve, module_names) for k, v in kwargs.items()},
    }


def plain_value(v: Any) -> Any:
    """Display-only JSON (tuples become lists); used for ``attrs``."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    if isinstance(v, (list, tuple)):
        return [plain_value(i) for i in v]
    return str(v)


# --------------------------------------------------------------------------- #
# Canonical call form (shared by constructor capture and op normalization)
# --------------------------------------------------------------------------- #


def _same(value: Any, default: Any) -> bool:
    if value is default:
        return True
    try:
        return type(value) is type(default) and bool(value == default)
    except Exception:
        return False


def _reduce_to_explicit(
    sig: inspect.Signature, values: dict[str, Any], skip_first: bool
) -> tuple[list[Any], dict[str, Any]]:
    """Required params -> positional; params with defaults -> kwargs only if non-default."""
    params = list(sig.parameters.values())[1 if skip_first else 0 :]
    var_pos = next((p for p in params if p.kind is p.VAR_POSITIONAL), None)
    has_varargs = var_pos is not None and bool(values.get(var_pos.name))
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    for p in params:
        if p.name not in values:
            continue
        v = values[p.name]
        if p.kind is p.VAR_POSITIONAL:
            args.extend(v)
        elif p.kind is p.VAR_KEYWORD:
            kwargs.update(v)
        elif p.kind is p.KEYWORD_ONLY:
            if p.default is p.empty or not _same(v, p.default):
                kwargs[p.name] = v
        elif p.default is p.empty or (has_varargs and p.kind is p.POSITIONAL_OR_KEYWORD):
            args.append(v)  # must stay positional
        elif p.kind is p.POSITIONAL_ONLY:
            args.append(v)
        elif not _same(v, p.default):
            kwargs[p.name] = v
    return args, kwargs


def canonical_call(func: Any, args: tuple, kwargs: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    """Normalize a call to Python-level functions (e.g. ``F.softmax``) against its signature.

    Needed because ``handle_torch_function`` re-dispatches such functions with every
    keyword spelled out (``dim=-1, _stacklevel=3, dtype=None``), while torch.fx records
    exactly what the user wrote. C builtins have no signature and are left untouched.
    """
    try:
        sig = inspect.signature(func)
        bound = sig.bind(*args, **kwargs)
    except (TypeError, ValueError):
        return tuple(args), dict(kwargs)
    new_args, new_kwargs = _reduce_to_explicit(sig, dict(bound.arguments), skip_first=False)
    return tuple(new_args), new_kwargs


# --------------------------------------------------------------------------- #
# Constructor capture
# --------------------------------------------------------------------------- #


@contextmanager
def capture_init() -> Iterator[None]:
    """Record the outermost ``__init__`` arguments of every nn.Module built in this block.

    Uses ``sys.setprofile`` (thread-local, no class patching). Patching
    ``nn.Module.__new__`` was rejected: CPython leaves the constructor slot broken
    even after the patch is deleted. Records live in the instance ``__dict__`` so
    ``copy.deepcopy`` clones (e.g. ``TransformerEncoder`` layers) inherit them.
    """
    previous = sys.getprofile()
    counter = itertools.count()
    active: list[tuple[Any, nn.Module]] = []  # (frame, module) of outermost __init__ calls

    def profiler(frame, event, arg):
        if event == "return" and active and active[-1][0] is frame:
            _, finished = active.pop()
            finished.__dict__[SPAN_ATTR][1] = next(counter)
        elif event == "call" and frame.f_code.co_name == "__init__":
            code = frame.f_code
            if code.co_argcount:
                local_vars = frame.f_locals
                self_obj = local_vars.get(code.co_varnames[0])
                if isinstance(self_obj, nn.Module) and INIT_ATTR not in self_obj.__dict__:
                    n = code.co_argcount + code.co_kwonlyargcount
                    names = list(code.co_varnames[1:n])
                    if code.co_flags & inspect.CO_VARARGS:
                        names.append(code.co_varnames[n])
                        n += 1
                    if code.co_flags & inspect.CO_VARKEYWORDS:
                        names.append(code.co_varnames[n])
                    values = {k: local_vars[k] for k in names if k in local_vars}
                    object.__setattr__(self_obj, INIT_ATTR, values)
                    object.__setattr__(self_obj, SPAN_ATTR, [next(counter), None])
                    active.append((frame, self_obj))
        if previous is not None:
            previous(frame, event, arg)

    sys.setprofile(profiler)
    try:
        yield
    finally:
        sys.setprofile(previous)


def attached_after_parent(module: nn.Module, parent: nn.Module) -> bool:
    """True if ``module`` was created after ``parent``'s constructor finished, i.e. it was
    assigned later (``self.net = resnet18(); self.net.fc = nn.Linear(512, 10)``)."""
    span, parent_span = module.__dict__.get(SPAN_ATTR), parent.__dict__.get(SPAN_ATTR)
    if not span or not parent_span or parent_span[1] is None:
        return False
    return span[0] > parent_span[1]


def creation_order(module: nn.Module) -> int:
    span = module.__dict__.get(SPAN_ATTR)
    return span[0] if span else -1


def explicit_init(module: nn.Module) -> tuple[list[Any], dict[str, Any]] | None:
    """Constructor call reduced to what the user wrote, or None if it was not captured."""
    values = module.__dict__.get(INIT_ATTR)
    if values is None:
        return None
    try:
        sig = inspect.signature(type(module).__init__)
    except (TypeError, ValueError):
        return None
    return _reduce_to_explicit(sig, values, skip_first=True)


# --------------------------------------------------------------------------- #
# Op names
# --------------------------------------------------------------------------- #

_OPERATOR_DUNDERS = {
    "add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "matmul", "and", "or",
    "xor", "lshift", "rshift", "lt", "le", "gt", "ge", "eq", "ne", "neg", "pos", "abs",
    "invert", "getitem",
}
_OPERATOR_FUNC = {"and": "and_", "or": "or_"}

# Python operators on tensors reach __torch_function__ as these plain methods
# (``x * y`` -> Tensor.mul, ``2 + x`` -> Tensor.add(x, 2)), so they are mapped back
# to ``operator.*`` -- only for the plain form (no kwargs such as ``alpha=``).
_METHOD_BINARY = {
    "add": "add", "sub": "sub", "mul": "mul", "div": "truediv", "remainder": "mod",
    "matmul": "matmul", "lt": "lt", "le": "le", "gt": "gt", "ge": "ge", "eq": "eq", "ne": "ne",
}
_METHOD_UNARY = {"neg": "neg", "positive": "pos", "abs": "abs"}
# In-place arithmetic is recorded as its out-of-place op: fx turns ``x += y`` into
# ``x = x + y`` (proxies have no __iadd__) while hooks see ``Tensor.add_``, and the
# dataflow is identical. (``y[i] = v`` is different: see operator.setitem.)
_METHOD_INPLACE = {"add_": "add", "sub_": "sub", "mul_": "mul", "div_": "truediv"}
_COMMUTATIVE = {"operator.add", "operator.mul"}


def raw_op_name(func: Any) -> str:
    return py_path(func)


def normalize_op(
    raw: str,
    args: tuple,
    kwargs: dict[str, Any],
    is_tensor: Callable[[Any], bool] = lambda a: isinstance(a, torch.Tensor),
) -> tuple[str, tuple, dict[str, Any]]:
    """Map tracer-specific spellings onto one canonical op name (and argument order)."""
    args = tuple(args)
    if raw.startswith("_operator."):
        raw = "operator." + raw[len("_operator.") :]
    if raw.startswith("operator.i") and raw[len("operator.i") :].rstrip("_") in _OPERATOR_DUNDERS:
        base = raw[len("operator.i") :].rstrip("_")
        raw = f"operator.{_OPERATOR_FUNC.get(base, base)}"
    if raw.startswith("torch.Tensor."):
        raw = "Tensor." + raw[len("torch.Tensor.") :]
    if raw.startswith("Tensor.__") and raw.endswith("__"):
        name = raw[len("Tensor.__") : -2]
        if name in _OPERATOR_DUNDERS:
            raw = f"operator.{_OPERATOR_FUNC.get(name, name)}"
        elif name[:1] == "r" and name[1:] in _OPERATOR_DUNDERS and len(args) == 2:
            raw = f"operator.{_OPERATOR_FUNC.get(name[1:], name[1:])}"
            args = (args[1], args[0])
        elif name[:1] == "i" and name[1:] in _OPERATOR_DUNDERS:
            raw = f"operator.{_OPERATOR_FUNC.get(name[1:], name[1:])}"
    elif raw.startswith("Tensor.") and not kwargs:
        method = raw[len("Tensor.") :]
        if method in _METHOD_BINARY and len(args) == 2:
            raw = f"operator.{_METHOD_BINARY[method]}"
        elif method in _METHOD_UNARY and len(args) == 1:
            raw = f"operator.{_METHOD_UNARY[method]}"
        elif method in _METHOD_INPLACE and len(args) == 2:
            raw = f"operator.{_METHOD_INPLACE[method]}"  # out-of-place equivalent
    if raw in _COMMUTATIVE and len(args) == 2 and not is_tensor(args[0]) and is_tensor(args[1]):
        args = (args[1], args[0])  # ``2 * x`` -> ``x * 2`` (how torch dispatches it)
    return raw, args, kwargs


def op_label(op: str, args: tuple) -> str:
    if op == "builtins.getattr" and len(args) > 1 and isinstance(args[1], str):
        return args[1]
    name = op.rsplit(".", 1)[-1]
    return name.rstrip("_") or name
