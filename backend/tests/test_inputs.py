"""Hardening: multiple / typed inputs, constructor args, mutation, determinism."""

from __future__ import annotations

import pytest

from engines import code_to_graph as engine
from engines.code_to_graph import CodeToGraphError, code_to_graph
from schemas.ir import GraphIR
from tests.test_code_to_graph import assert_well_formed, flatten, incoming
from tests.test_models import canonical

HEADER = "import torch\nimport torch.nn as nn\n\n"


def both_tracers(monkeypatch, code: str, class_name: str, inputs, **kw) -> tuple[GraphIR, GraphIR]:
    fx_graph = code_to_graph(code, class_name, inputs, **kw)
    with monkeypatch.context() as m:
        m.setattr(engine, "_trace_fx", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("forced")))
        hook_graph = code_to_graph(code, class_name, inputs, **kw)
    return fx_graph, hook_graph


def op_nodes(g: GraphIR, label: str):
    return [n for n in flatten(g.nodes) if n.type == "op" and n.label == label]


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #

TWO_INPUTS = HEADER + """
class Fuse(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x, y):
        return self.fc(x) + y
"""

OPTIONAL_MASK = HEADER + """
class Masked(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x, mask=None, scale: float = 2.0):
        h = self.fc(x)
        if mask is not None:
            h = h * mask
        return h * scale
"""


def test_two_inputs_become_two_io_nodes(monkeypatch):
    g, hooks = both_tracers(monkeypatch, TWO_INPUTS, "Fuse", [[2, 8], [2, 8]])
    assert_well_formed(g)
    assert g.trace_info["method"] == "torch.fx"
    assert [(i.name, i.shape) for i in g.inputs] == [("x", [2, 8]), ("y", [2, 8])]
    io_inputs = [n for n in g.nodes if n.type == "io" and n.id != "output"]
    assert [(n.id, n.label, n.params["index"]) for n in io_inputs] == [("input", "x", 0), ("input_1", "y", 1)]
    add = op_nodes(g, "add")[0]
    assert sorted((e.source, e.target_arg) for e in incoming(g, add.id)) == [("fc", "0"), ("input_1", "1")]
    assert canonical(g) == canonical(hooks)


def test_unpassed_optional_argument_is_specialized_quietly(monkeypatch, capfd):
    g, hooks = both_tracers(monkeypatch, OPTIONAL_MASK, "Masked", [[2, 8]])
    assert g.trace_info["method"] == "torch.fx" and g.trace_info["warnings"] == []
    assert capfd.readouterr().err == ""  # no ShapeProp traceback in the server log
    assert [n.params["call"]["args"] for n in op_nodes(g, "mul")] == [[{"$input": "0"}, 2.0]]
    assert canonical(g) == canonical(hooks)


def test_optional_argument_can_be_passed_as_an_input(monkeypatch):
    g, hooks = both_tracers(monkeypatch, OPTIONAL_MASK, "Masked", [[2, 8], [2, 8]])
    assert [i.name for i in g.inputs] == ["x", "mask"]
    masked = next(n for n in op_nodes(g, "mul") if n.params["call"]["args"][1] == {"$input": "1"})
    assert {e.target_arg: e.source for e in incoming(g, masked.id)} == {"0": "fc", "1": "input_1"}
    assert canonical(g) == canonical(hooks)


def test_wrong_number_of_inputs_is_a_clear_error():
    with pytest.raises(CodeToGraphError) as few:
        code_to_graph(TWO_INPUTS, "Fuse", [[2, 8]])
    assert few.value.stage == "load"
    assert "requires 2 input(s) (x, y) but 1 was given" in few.value.message
    with pytest.raises(CodeToGraphError) as many:
        code_to_graph(TWO_INPUTS, "Fuse", [[2, 8]] * 3)
    assert "takes 2 input(s) (x, y) but 3 were given" in many.value.message


def test_int_token_ids_work_on_a_real_device():
    code = HEADER + """
class Tokens(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 16)

    def forward(self, ids):
        h = self.emb(ids)
        if ids.sum() >= 0:  # value-dependent: forces cuda/cpu instead of meta
            h = h * 2
        return h.mean(1)
"""
    g = code_to_graph(code, "Tokens", [{"shape": [2, 7], "dtype": "int64"}])
    assert g.trace_info["device"] in ("cuda", "cpu")
    assert g.inputs[0].dtype == "int64"
    assert [e.tensor_shape for e in incoming(g, "output")] == [[2, 16]]


def test_unsupported_dtype():
    with pytest.raises(CodeToGraphError, match="Unsupported dtype"):
        code_to_graph(TWO_INPUTS, "Fuse", [{"shape": [2, 8], "dtype": "complex64"}] * 2)


# --------------------------------------------------------------------------- #
# Constructor arguments
# --------------------------------------------------------------------------- #

NEEDS_ARGS = HEADER + """
class Head(nn.Module):
    def __init__(self, num_classes, act=nn.ReLU, hidden=16):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(8, hidden), act())
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, x):
        return self.out(self.body(x))
"""


def test_init_args_are_evaluated_in_the_snippet_namespace():
    g = code_to_graph(NEEDS_ARGS, "Head", [2, 8], init_args="7, act=nn.GELU")
    assert g.modules[""]["init"] == {"args": [7], "kwargs": {"act": {"$py": "torch.nn.GELU"}}}
    assert [e.tensor_shape for e in incoming(g, "output")] == [[2, 7]]
    assert [n.label for n in flatten(g.nodes) if n.source_ref == "body.1"] == ["GELU"]


def test_missing_init_args_reports_instantiate_error():
    with pytest.raises(CodeToGraphError) as info:
        code_to_graph(NEEDS_ARGS, "Head", [2, 8])
    assert info.value.stage == "instantiate" and "num_classes" in info.value.message


@pytest.mark.parametrize(
    "text, expected",
    [("num_classes=", "init_args: SyntaxError"), ("num_classes=undefined_name", "init_args: NameError")],
)
def test_bad_init_args_are_load_errors(text, expected):
    with pytest.raises(CodeToGraphError) as info:
        code_to_graph(NEEDS_ARGS, "Head", [2, 8], init_args=text)
    assert info.value.stage == "load" and info.value.message.startswith(expected)


# --------------------------------------------------------------------------- #
# Mutation
# --------------------------------------------------------------------------- #

SETITEM = HEADER + """
class Assign(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        y = self.fc(x)
        y[:, 0] = 0
        y[:, 1] = x[:, 2]
        return y * 2
"""


def test_indexed_assignment_is_recorded_as_setitem():
    g = code_to_graph(SETITEM, "Assign", [2, 8])
    assert_well_formed(g)
    first, second = op_nodes(g, "setitem")
    assert first.params == {
        "op": "operator.setitem",
        "call": {"args": [{"$input": "0"}, {"$tuple": [{"$slice": [None, None, None]}, 0]}, 0], "kwargs": {}},
    }
    assert first.output_shapes == [[2, 8]]
    assert [(e.source, e.target_arg) for e in incoming(g, first.id)] == [("fc", "0")]
    # The second assignment writes a tensor and builds on the first one's result.
    assert sorted((e.source, e.target_arg) for e in incoming(g, second.id)) == sorted(
        [(first.id, "0"), (op_nodes(g, "getitem")[0].id, "2")]
    )
    mul = op_nodes(g, "mul")[0]
    assert [e.source for e in incoming(g, mul.id)] == [second.id]  # later reads see the assignment


def test_augmented_assignment_matches_across_tracers(monkeypatch):
    code = HEADER + """
class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        out = self.fc(x)
        out += x
        return out
"""
    g, hooks = both_tracers(monkeypatch, code, "Residual", [2, 8])
    assert [n.params["op"] for n in op_nodes(g, "add")] == ["operator.add"]
    assert canonical(g) == canonical(hooks)


def test_unassigned_inplace_call_is_followed():
    code = HEADER + """
class Accumulate(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        y = self.fc(x)
        y.add_(x)
        return y
"""
    g = code_to_graph(code, "Accumulate", [2, 8])
    assert g.trace_info["method"] == "forward_hooks"  # fx would return the pre-add ``y``
    add = op_nodes(g, "add")[0]
    assert [e.source for e in incoming(g, "output")] == [add.id]


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #


def test_plain_config_objects_are_encoded_losslessly():
    code = HEADER + """
class Config:
    def __init__(self, width, act):
        self.width = width
        self.act = act


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.width, cfg.width)
        self.act = cfg.act()

    def forward(self, x):
        return self.act(self.fc(x))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block(Config(8, nn.GELU))

    def forward(self, x):
        return self.block(x)
"""
    g = code_to_graph(code, "Net", [2, 8], depth=1)
    block = [n for n in g.nodes if n.source_ref == "block"][0]
    assert block.params["init"]["args"] == [
        {"$object": {"class": "__user__.Config", "state": {"width": 8, "act": {"$py": "torch.nn.GELU"}}}}
    ]


def test_unreproducible_values_are_deterministic_reprs():
    code = HEADER + """
class Config:
    def __init__(self):
        self.table = torch.zeros(3)  # tensors in config objects are not reproducible


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        return self.fc(x)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block(Config())

    def forward(self, x):
        return self.block(x)
"""
    a = code_to_graph(code, "Net", [2, 8], depth=1)
    b = code_to_graph(code, "Net", [2, 8], depth=1)
    block = [n for n in a.nodes if n.source_ref == "block"][0]
    assert block.params["init"] == {"args": [{"$repr": "<nn_sandbox_user_code.Config object>"}], "kwargs": {}}
    assert a.model_dump_json() == b.model_dump_json()
