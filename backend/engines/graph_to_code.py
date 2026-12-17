"""Phase 3: GraphIR -> Python source ("flat forward" style).

The generated module defines one ``nn.Module`` named after the traced model:

* ``__init__`` rebuilds every top-level sub-module from its recorded constructor call
  (``GraphIR.modules``), then re-attaches modules that were assigned after their parent
  was built, then recreates the root's own parameters / buffers. The module tree (and
  so the ``state_dict`` keys) matches the traced model, so its weights load unchanged.
* ``forward`` has one statement per graph node, down to the traced depth, with a shape
  comment. An expanded ``nn.Sequential`` whose children form a plain chain is folded
  into one call.
* Classes and helpers defined in the traced snippet are copied in when the graph uses
  them (e.g. a depth-limited ``ResidualBlock``).

This module only produces text; nothing is executed here. ``instrument=True`` wraps
every forward statement in ``_nn_rec(node_id, deps, thunk)`` for shape validation
(see ``engines/validate.py``).
"""

from __future__ import annotations

import ast
import heapq
import keyword
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

from schemas.ir import GraphIR, IREdge, IRNode

MAX_LINE = 100
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_ATOM = re.compile(r"[A-Za-z_][\w.]*(\[[^\[\]]*\])*\Z")
_NUMBER = re.compile(r"\d+(\.\d*)?([eE][+-]?\d+)?\Z")

_BINARY = {
    "add": "+", "sub": "-", "mul": "*", "truediv": "/", "floordiv": "//", "mod": "%",
    "pow": "**", "matmul": "@", "and_": "&", "or_": "|", "xor": "^", "lshift": "<<",
    "rshift": ">>", "lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!=",
}
_UNARY = {"neg": "-", "pos": "+", "invert": "~"}
# Names the generated code relies on; node variables must not shadow them.
_RESERVED = {
    "self", "torch", "nn", "F", "operator", "functools", "collections", "_restore", "_nn_rec",
    "super", "abs", "float", "getattr", "slice", "None", "True", "False",
}


class CodegenError(Exception):
    def __init__(self, message: str, node_id: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.node_id = node_id

    def to_dict(self) -> dict[str, Any]:
        return {"stage": "codegen", "error": self.message, "node_id": self.node_id}


@dataclass
class CodegenResult:
    code: str
    class_name: str
    warnings: list[str] = field(default_factory=list)
    # 1-based line in ``code`` -> node id (forward) or "module:<qualname>" (__init__)
    line_map: dict[int, str] = field(default_factory=dict)


def graph_to_code(graph: GraphIR | dict[str, Any], *, instrument: bool = False) -> CodegenResult:
    if not isinstance(graph, GraphIR):
        graph = GraphIR.model_validate(graph)
    return _Codegen(graph, instrument).run()


def identifier(text: str) -> str:
    name = re.sub(r"\W", "_", text).strip("_") or "v"
    return f"_{name}" if name[0].isdigit() else name


def _module_of(path: str) -> str:
    """Module part of a dotted path: up to the first Capitalized segment (a class)."""
    parts = path.split(".")
    for i, part in enumerate(parts):
        if part[:1].isupper():
            return ".".join(parts[:i])
    return ".".join(parts[:-1])


def _atom(expr: str) -> str:
    return expr if _ATOM.fullmatch(expr) or _NUMBER.fullmatch(expr) else f"({expr})"


def user_definitions(source: str, root_class: str) -> str:
    """The snippet's imports, functions, classes (minus the traced root class) and simple
    assignments; top-level statements such as ``model = Net()`` are dropped."""
    tree = ast.parse(source)
    lines = source.splitlines()
    blocks: list[str] = []
    previous_import = False
    for node in tree.body:
        is_import = isinstance(node, (ast.Import, ast.ImportFrom))
        keep = isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef))
        if isinstance(node, ast.ClassDef):
            keep = node.name != root_class
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            keep = not any(
                isinstance(n, ast.Name) and n.id == root_class for n in ast.walk(node)
            )
        if keep:
            start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
            text = "\n".join(lines[start - 1 : node.end_lineno])
            if is_import and previous_import:
                blocks[-1] += "\n" + text  # keep import groups together
            else:
                blocks.append(text)
            previous_import = is_import
    return "\n\n\n".join(blocks)


class _Codegen:
    def __init__(self, graph: GraphIR, instrument: bool) -> None:
        self.g = graph
        self.instrument = instrument
        self.modules = graph.modules
        self.imports: set[str] = {"import torch", "import torch.nn as nn"}
        self.needs_user = False
        self.needs_restore = False
        self.warnings: list[str] = []

        self.leaves: list[IRNode] = []
        self.containers: list[IRNode] = []

        def walk(nodes: list[IRNode]) -> None:
            for n in nodes:
                (self.containers if n.children else self.leaves).append(n)
                walk(n.children)

        walk(graph.nodes)
        self.by_id = {n.id: n for n in self.leaves}
        self.in_edges: dict[str, dict[str, IREdge]] = defaultdict(dict)
        self.out_edges: dict[str, list[IREdge]] = defaultdict(list)
        for e in graph.edges:
            self.in_edges[e.target][e.target_arg or ""] = e
            self.out_edges[e.source].append(e)
        self.var: dict[str, str] = {}
        self._ctor_stack: list[str] = []

    # ------------------------------------------------------------------ helpers
    def ref(self, path: str) -> str:
        """Expression for a dotted path, recording the import it needs."""
        if path.startswith("__user__."):
            self.needs_user = True
            return path[len("__user__.") :]
        if path.startswith("builtins."):
            return path[len("builtins.") :]
        if path.startswith("torch.nn.functional."):
            self.imports.add("import torch.nn.functional as F")
            return "F." + path[len("torch.nn.functional.") :]
        if path.startswith("torch.nn.") and path.count(".") == 2:
            return "nn." + path.split(".")[-1]
        module = _module_of(path)
        if module and module not in ("torch", "torch.nn"):
            self.imports.add(f"import {module}")
        return path

    def self_path(self, qualname: str) -> str:
        expr = "self"
        segments = qualname.split(".") if qualname else []
        for i, seg in enumerate(segments):
            parent = self.modules.get(".".join(segments[:i]), {}).get("class_path")
            if parent in ("torch.nn.Sequential", "torch.nn.ModuleList") and seg.isdigit():
                expr += f"[{seg}]"
            elif parent == "torch.nn.ModuleDict":
                expr += f"[{seg!r}]"
            elif _IDENT.fullmatch(seg) and not keyword.iskeyword(seg):
                expr += f".{seg}"
            else:
                expr = f"getattr({expr}, {seg!r})"
        return expr

    def call(
        self, callee: str, parts: list[str], indent: int, brackets: str = "()", lead: int = 0
    ) -> str:
        """``callee(a, b)`` on one line if it fits, else one part per line (hanging indent).
        ``indent`` is the column where the enclosing statement starts; ``lead`` is the width
        of text before the call on its first line (``self.stem = ``)."""
        open_, close = brackets
        single = f"{callee}{open_}{', '.join(parts)}{close}"
        if "\n" not in single and indent + lead + len(single) <= MAX_LINE:
            return single
        pad = " " * (indent + 4)
        return f"{callee}{open_}\n" + "".join(f"{pad}{p},\n" for p in parts) + " " * indent + close

    def render(
        self,
        v: Any,
        *,
        slot: Callable[[str], str] | None = None,
        indent: int = 0,
        node_id: str | None = None,
    ) -> str:
        def rec(item: Any) -> str:
            return self.render(item, slot=slot, indent=indent + 4, node_id=node_id)

        if v is None or isinstance(v, (bool, int, float, str)):
            return repr(v)
        if isinstance(v, list):
            return self.call("", [rec(i) for i in v], indent, "[]")
        if not isinstance(v, dict):
            raise CodegenError(f"Unexpected value {v!r} in the graph.", node_id)
        if "$input" in v:
            if slot is None:
                raise CodegenError("A tensor input appears outside a call.", node_id)
            return slot(v["$input"])
        if "$tuple" in v:
            items = [rec(i) for i in v["$tuple"]]
            if len(items) == 1:
                return f"({items[0]},)"
            return self.call("", items, indent)
        if "$slice" in v:
            return f"slice({', '.join(rec(i) for i in v['$slice'])})"
        if "$ellipsis" in v:
            return "..."
        if "$py" in v:
            return self.ref(v["$py"])
        if "$device" in v:
            return f"torch.device({v['$device']!r})"
        if "$input_device" in v:
            return f"{self.first_input}.device" if slot is not None else "None"
        if "$float" in v:
            return f"float({v['$float']!r})"
        if "$module" in v:
            return self.module_ctor(v["$module"], indent)
        if "$new" in v:
            spec = v["$new"]
            return self.ctor(spec["class_path"], spec["init"], indent, spec["class_path"])
        if "$partial" in v:
            self.imports.add("import functools")
            p = v["$partial"]
            parts = [rec(p["func"])] + [rec(a) for a in p["args"]]
            parts += [f"{k}={rec(a)}" for k, a in p["kwargs"].items()]
            return self.call("functools.partial", parts, indent)
        if "$object" in v:
            self.needs_restore = True
            o = v["$object"]
            return self.call("_restore", [self.ref(o["class"]), rec(o["state"])], indent)
        if "$ordered" in v:
            self.imports.add("import collections")
            items = [f"({rec(k)}, {rec(val)})" for k, val in v["$ordered"]]
            return f"collections.OrderedDict([{', '.join(items)}])"
        if "$repr" in v:
            raise CodegenError(f"The value {v['$repr']!r} cannot be reproduced in code.", node_id)
        parts = [f"{k!r}: {rec(val)}" for k, val in v.items()]
        return "{" + ", ".join(parts) + "}"

    def call_parts(self, call: dict[str, Any], *, slot=None, indent: int = 0, node_id=None) -> list[str]:
        parts = [self.render(a, slot=slot, indent=indent + 4, node_id=node_id) for a in call.get("args", [])]
        for k, a in call.get("kwargs", {}).items():
            value = self.render(a, slot=slot, indent=indent + 4, node_id=node_id)
            parts.append(f"{k}={value}" if _IDENT.fullmatch(k) else f"**{{{k!r}: {value}}}")
        return parts

    def index(self, v: Any, slot) -> str:
        """Subscript text: ``x[:, -1]`` rather than ``x[(slice(None, None, None), -1)]``."""

        def item(i: Any) -> str:
            if isinstance(i, dict) and "$slice" in i:
                a, b, c = (("" if s is None else self.render(s, slot=slot)) for s in i["$slice"])
                return f"{a}:{b}" + (f":{c}" if c else "")
            if isinstance(i, dict) and "$ellipsis" in i:
                return "..."
            return self.render(i, slot=slot)

        if isinstance(v, dict) and "$tuple" in v:
            items = [item(i) for i in v["$tuple"]]
            return items[0] + "," if len(items) == 1 else ", ".join(items)
        return item(v)

    # ------------------------------------------------------------- __init__
    def ctor(self, class_path: str, init: dict[str, Any] | None, indent: int, what: str, lead: int = 0) -> str:
        if init is None:
            raise CodegenError(f"Module '{what}' ({class_path}) has no recorded constructor call.")
        parts = self.call_parts(init, indent=indent, node_id=None)
        return self.call(self.ref(class_path), parts, indent, lead=lead)

    def module_ctor(self, qualname: str, indent: int, lead: int = 0) -> str:
        spec = self.modules.get(qualname)
        if spec is None:
            raise CodegenError(f"Module '{qualname}' is missing from the graph's module table.")
        if qualname in self._ctor_stack:
            raise CodegenError(f"Module '{qualname}' refers to itself.")
        self._ctor_stack.append(qualname)
        try:
            return self.ctor(spec["class_path"], spec.get("init"), indent, qualname, lead)
        except CodegenError as exc:
            exc.node_id = exc.node_id or self.node_for_module(qualname)
            raise
        finally:
            self._ctor_stack.pop()

    def node_for_module(self, qualname: str) -> str | None:
        return next((n.id for n in self.leaves if n.source_ref == qualname), None)

    def init_lines(self) -> list[tuple[str, str | None]]:
        out: list[tuple[str, str | None]] = [("super().__init__()", None)]
        for q in [q for q in self.modules if q and "." not in q]:
            target = f"self.{q} = " if _IDENT.fullmatch(q) else f"self.add_module({q!r}, "
            ctor = self.module_ctor(q, 8, lead=len(target))
            stmt = target + ctor + ("" if _IDENT.fullmatch(q) else ")")
            out.append((stmt, f"module:{q}"))
        attached = sorted(
            (q for q, spec in self.modules.items() if spec.get("attached")),
            key=lambda q: self.modules[q].get("seq", 0),
        )
        for q in attached:
            parent, _, name = q.rpartition(".")
            target = f"{self.self_path(parent)}.add_module({name!r}, "
            out.append((target + self.module_ctor(q, 8, lead=len(target) + 1) + ")", f"module:{q}"))
        for name, t in self.modules.get("", {}).get("tensors", {}).items():
            empty = f"torch.empty({t['shape']}, dtype=torch.{t['dtype']})"
            if t["kind"] == "parameter":
                grad = "" if t.get("requires_grad", True) else ", requires_grad=False"
                out.append((f"self.{name} = nn.Parameter({empty}{grad})", None))
            else:
                persistent = "" if t.get("persistent", True) else ", persistent=False"
                out.append((f"self.register_buffer({name!r}, {empty}{persistent})", None))
        return out

    # -------------------------------------------------------------- forward
    def live_nodes(self) -> set[str]:
        live = {n.id for n in self.leaves if n.type == "io" and n.id != "output"}
        stack = ["output"]
        while stack:
            nid = stack.pop()
            if nid in live and nid != "output":
                continue
            live.add(nid)
            stack.extend(e.source for e in self.in_edges[nid].values())
        return live

    def ordered(self, live: set[str]) -> list[IRNode]:
        position = {n.id: i for i, n in enumerate(self.leaves)}
        indegree = {nid: 0 for nid in live}
        for nid in live:
            for e in self.in_edges[nid].values():
                if e.source in live:
                    indegree[nid] += 1
        heap = [(position[nid], nid) for nid, d in indegree.items() if d == 0]
        heapq.heapify(heap)
        order: list[IRNode] = []
        while heap:
            _, nid = heapq.heappop(heap)
            order.append(self.by_id[nid])
            for e in self.out_edges[nid]:
                if e.target in indegree:
                    indegree[e.target] -= 1
                    if indegree[e.target] == 0:
                        heapq.heappush(heap, (position[e.target], e.target))
        if len(order) != len(live):
            raise CodegenError("The graph has a cycle.")
        return order

    def foldable_sequentials(self, live: set[str]) -> dict[str, IRNode]:
        """first child id -> container, for Sequentials that are a plain chain."""
        folds: dict[str, IRNode] = {}
        if self.instrument:
            return folds
        plain = {"args": [{"$input": "0"}], "kwargs": {}}
        for c in self.containers:
            q = c.source_ref or ""
            if self.modules.get(q, {}).get("class_path") != "torch.nn.Sequential":
                continue
            kids = c.children
            expected = [m for m in self.modules if m.rpartition(".")[0] == q and m != q]
            if (
                not kids
                or [k.source_ref for k in kids] != expected
                or any(k.children or k.type not in ("module", "primitive") for k in kids)
                or any(k.id not in live or k.params.get("call") != plain for k in kids)
                or any("outputs" in k.params for k in kids[:-1])
            ):
                continue
            chain = all(
                set(self.in_edges[k.id]) == {"0"}
                and (i == 0 or self.in_edges[k.id]["0"].source == kids[i - 1].id)
                for i, k in enumerate(kids)
            ) and all(
                [e.target for e in self.out_edges[k.id]] == [kids[i + 1].id]
                for i, k in enumerate(kids[:-1])
            )
            if chain and self.in_edges[kids[0].id]["0"].source not in {k.id for k in kids}:
                folds[kids[0].id] = c
        return folds

    def access(self, structure: Any, k: int) -> str:
        def find(s: Any, path: str) -> str | None:
            if isinstance(s, dict):
                if s.get("$output") == k and len(s) == 1:
                    return path
                items = s["$tuple"] if "$tuple" in s else None
                if items is not None:
                    return next((r for i, x in enumerate(items) if (r := find(x, f"{path}[{i}]")) is not None), None)
                return next((r for key, x in s.items() if (r := find(x, f"{path}[{key!r}]")) is not None), None)
            if isinstance(s, list):
                return next((r for i, x in enumerate(s) if (r := find(x, f"{path}[{i}]")) is not None), None)
            return None

        found = find(structure, "")
        if found is None:
            raise CodegenError(f"Output {k} not found in a node's result structure.")
        return found

    def slot_fn(self, node: IRNode, deps: list[str]) -> Callable[[str], str]:
        def slot(path: str) -> str:
            edge = self.in_edges[node.id].get(path)
            if edge is None or edge.source not in self.var:
                raise CodegenError(f"Input '{path}' of '{node.id}' is not connected.", node.id)
            base = self.var[edge.source]
            if base not in deps:
                deps.append(base)
            source = self.by_id[edge.source]
            outputs = source.params.get("outputs")
            return base + self.access(outputs, edge.source_output) if outputs is not None else base

        return slot

    def node_expr(self, n: IRNode, slot) -> str:
        p = n.params
        call = p.get("call", {"args": [], "kwargs": {}})
        if n.type in ("module", "primitive"):
            return self.call(self.self_path(n.source_ref or ""), self.call_parts(call, slot=slot, indent=8, node_id=n.id), 8)
        op = p.get("op", "")
        if op == "get_attr":
            return self.self_path(p["target"])
        args = [self.render(a, slot=slot, node_id=n.id) for a in call.get("args", [])]
        kwargs = call.get("kwargs", {})
        if op.startswith("operator.") and not kwargs:
            name = op[len("operator.") :]
            if name in _BINARY and len(args) == 2:
                return f"{_atom(args[0])} {_BINARY[name]} {_atom(args[1])}"
            if name in _UNARY and len(args) == 1:
                return f"{_UNARY[name]}{_atom(args[0])}"
            if name == "abs" and len(args) == 1:
                return f"abs({args[0]})"
            if name == "getitem" and len(args) == 2:
                return f"{_atom(args[0])}[{self.index(call['args'][1], slot)}]"
        if op == "builtins.getattr" and len(args) == 2 and isinstance(call["args"][1], str):
            attr = call["args"][1]
            return f"{_atom(args[0])}.{attr}" if _IDENT.fullmatch(attr) else f"getattr({args[0]}, {attr!r})"
        parts = self.call_parts(call, slot=slot, indent=8, node_id=n.id)
        if op.startswith("Tensor.") and parts:
            return self.call(f"{_atom(parts[0])}.{op[len('Tensor.') :]}", parts[1:], 8)
        if op.startswith("operator."):
            self.imports.add("import operator")
        return self.call(self.ref(op), parts, 8)

    def forward_lines(self, order: list[IRNode], live: set[str]) -> list[tuple[str, str | None, str]]:
        """(statement, node id, shape comment)."""
        used = set(_RESERVED) | set(keyword.kwlist)

        def fresh(base: str) -> str:
            name, i = base, 1
            while name in used or keyword.iskeyword(name):
                name, i = f"{base}_{i}", i + 1
            used.add(name)
            return name

        for n in order:
            if n.type == "io" and n.id != "output":
                index = n.params.get("index", 0)
                spec = self.g.inputs[index] if index < len(self.g.inputs) else None
                self.var[n.id] = fresh(identifier(spec.name if spec else n.label))
        inputs = [self.var[n.id] for n in order if n.type == "io" and n.id != "output"]
        self.first_input = inputs[0] if inputs else "None"

        folds = self.foldable_sequentials(live)
        skip: set[str] = set()
        out: list[tuple[str, str | None, str]] = []
        for n in order:
            if n.id in skip or (n.type == "io" and n.id != "output"):
                continue
            deps: list[str] = []
            if n.id == "output":
                ret = n.params.get("call", {}).get("args", [None])
                out.append((f"return {self.render(ret[0], slot=self.slot_fn(n, deps), node_id=n.id)}", n.id, ""))
                continue
            if n.id in folds:
                container = folds[n.id]
                kids = container.children
                skip.update(k.id for k in kids[1:])
                name = fresh(identifier((container.source_ref or "seq").replace(".", "_")))
                arg = self.slot_fn(kids[0], deps)("0")
                self.var[kids[-1].id] = name
                out.append((f"{name} = {self.self_path(container.source_ref or '')}({arg})", container.id, _shape_comment(kids[-1])))
                continue
            slot = self.slot_fn(n, deps)
            name = fresh(identifier(n.id))
            if n.params.get("op") == "operator.setitem":
                call = n.params["call"]
                target = self.render(call["args"][0], slot=slot, node_id=n.id)
                value = self.render(call["args"][2], slot=slot, node_id=n.id)
                if self.instrument:
                    self.imports.add("import operator")
                    idx = self.render(call["args"][1], slot=slot, node_id=n.id)
                    expr = f"(operator.setitem({target}, {idx}, {value}), {target})[1]"
                    out.append((self.wrap(n, name, expr, deps), n.id, _shape_comment(n)))
                else:
                    out.append((f"{name} = {target}", n.id, "in-place below"))
                    out.append((f"{name}[{self.index(call['args'][1], slot)}] = {value}", n.id, _shape_comment(n)))
                self.var[n.id] = name
                continue
            expr = self.node_expr(n, slot)
            self.var[n.id] = name
            out.append((self.wrap(n, name, expr, deps), n.id, _shape_comment(n)))
        return out

    def wrap(self, n: IRNode, name: str, expr: str, deps: list[str]) -> str:
        if not self.instrument:
            return f"{name} = {expr}"
        dep_tuple = "(" + "".join(f"{d}, " for d in deps).rstrip(" ") + ")"
        return f"{name} = _nn_rec({n.id!r}, {dep_tuple}, lambda: {expr})"

    # ------------------------------------------------------------------ main
    def run(self) -> CodegenResult:
        if "output" not in self.by_id:
            raise CodegenError("The graph has no output node.")
        live = self.live_nodes()
        dropped = [n.id for n in self.leaves if n.id not in live]
        if dropped:
            self.warnings.append(
                f"Dropped {len(dropped)} node(s) whose results are never used: {', '.join(dropped[:5])}"
                + ("..." if len(dropped) > 5 else "")
            )
        if self.g.trace_info.get("method") == "forward_hooks":
            self.warnings.append(
                "This graph was traced with forward hooks: control flow is fixed to the branches "
                "taken for the example inputs."
            )
        order = self.ordered(live)
        forward = self.forward_lines(order, live)
        init = self.init_lines()
        class_name = identifier(self.g.model_name)

        body: list[tuple[str, str | None]] = []
        if self.needs_user:
            if not self.g.source:
                raise CodegenError("The graph uses classes from the traced snippet, but its source is missing.")
            body += [("# --- From the traced snippet " + "-" * 50, None)]
            body += [(line, None) for line in user_definitions(self.g.source, class_name).splitlines()]
            body += [("", None), ("", None)]
        if self.needs_restore:
            body += [(line, None) for line in _RESTORE_HELPER.splitlines()] + [("", None), ("", None)]

        method = self.g.trace_info.get("method", "?")
        depth = self.g.trace_info.get("depth", "?")
        body.append((f"class {class_name}(nn.Module):", None))
        body.append((f'    """Generated from {self.g.model_name!r} (depth {depth}, traced with {method})."""', None))
        body.append(("", None))
        body.append(("    def __init__(self):", None))
        for stmt, tag in init:
            # Continuation lines already carry absolute indentation (statements start at col 8).
            for i, line in enumerate(stmt.splitlines()):
                body.append((f"        {line}" if i == 0 else line, tag))
        body.append(("", None))
        args = ", ".join(["self"] + [self.var[n.id] for n in order if n.type == "io" and n.id != "output"])
        body.append((f"    def forward({args}):", None))
        width = min(max((len(s) for s, _, c in forward if c and "\n" not in s), default=0), 60)
        for stmt, tag, comment in forward:
            lines = stmt.splitlines()
            for i, line in enumerate(lines):
                text = f"        {line}" if i == 0 else line
                if comment and i == len(lines) - 1 and not self.instrument:
                    text = (text.ljust(width + 8) if len(lines) == 1 else text) + f"  # {comment}"
                body.append((text, tag))

        header = [
            "# Generated by NN Architecture Sandbox (graph -> code).",
            *sorted(self.imports, key=lambda s: (not s.startswith("import torch"), s)),
            "",
            "",
        ]
        lines = [(h, None) for h in header] + body
        code = "\n".join(text for text, _ in lines).rstrip() + "\n"
        line_map = {i + 1: tag for i, (_, tag) in enumerate(lines) if tag}
        return CodegenResult(code=code, class_name=class_name, warnings=self.warnings, line_map=line_map)


def _shape_comment(n: IRNode) -> str:
    shapes = n.output_shapes
    if not shapes:
        return ""
    return ", ".join(str(s) for s in shapes) if len(shapes) > 1 else str(shapes[0])


_RESTORE_HELPER = '''def _restore(cls, state):
    """Rebuild a plain config object from its attributes."""
    obj = cls.__new__(cls)
    obj.__dict__.update(state)
    return obj'''
