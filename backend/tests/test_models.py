"""Round-trip readiness on realistic models: canonical params, slots, tracer agreement."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Iterator

import pytest

from engines import code_to_graph as engine
from engines.code_to_graph import code_to_graph
from schemas.ir import GraphIR, IRNode
from tests.models import MODELS
from tests.test_code_to_graph import assert_well_formed, flatten, incoming


def trace(name: str, depth: int = 2) -> GraphIR:
    spec = MODELS[name]
    return code_to_graph(spec.code, spec.class_name, spec.input_shape, depth=depth)


def trace_with_hooks(monkeypatch, name: str, depth: int = 2) -> GraphIR:
    def fail(*args, **kwargs):
        raise RuntimeError("forced fx failure")

    with monkeypatch.context() as m:
        m.setattr(engine, "_trace_fx", fail)
        return trace(name, depth)


def walk_with_parent(nodes: list[IRNode], parent: str | None = None) -> Iterator[tuple[IRNode, str | None]]:
    for n in nodes:
        yield n, parent
        yield from walk_with_parent(n.children, n.source_ref)


def input_slots(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        if set(value) == {"$input"}:
            yield value["$input"]
        else:
            for v in value.values():
                yield from input_slots(v)
    elif isinstance(value, list):
        for v in value:
            yield from input_slots(v)


def canonical(g: GraphIR) -> tuple[Counter, Counter]:
    """Graph signature independent of node ids (which differ between tracers)."""
    key = {n.id: (n.type, n.label, n.source_ref) for n in flatten(g.nodes)}
    nodes = Counter(
        (
            key[n.id],
            parent,
            json.dumps(n.params, sort_keys=True),
            json.dumps(n.input_shapes),
            json.dumps(n.output_shapes),
            n.collapsed,
        )
        for n, parent in walk_with_parent(g.nodes)
    )
    edges = Counter(
        (key[e.source], e.source_output, key[e.target], e.target_arg, tuple(e.tensor_shape or ()))
        for e in g.edges
    )
    return nodes, edges


def nodes_where(g: GraphIR, **match) -> list[IRNode]:
    return [n for n in flatten(g.nodes) if all(getattr(n, k) == v for k, v in match.items())]


# --------------------------------------------------------------------------- #
# Invariants on every model
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_tracers_agree(monkeypatch, name, depth):
    fx_graph = trace(name, depth)
    assert fx_graph.trace_info["method"] == "torch.fx", fx_graph.trace_info
    hook_graph = trace_with_hooks(monkeypatch, name, depth)
    assert hook_graph.trace_info["method"] == "forward_hooks"

    fx_nodes, fx_edges = canonical(fx_graph)
    hook_nodes, hook_edges = canonical(hook_graph)
    assert fx_nodes - hook_nodes == Counter() and hook_nodes - fx_nodes == Counter(), (
        f"only fx: {list(fx_nodes - hook_nodes)}\nonly hooks: {list(hook_nodes - fx_nodes)}"
    )
    assert fx_edges == hook_edges, (
        f"only fx: {list(fx_edges - hook_edges)}\nonly hooks: {list(hook_edges - fx_edges)}"
    )


@pytest.mark.parametrize("name", list(MODELS))
def test_every_slot_has_exactly_one_edge(name):
    g = trace(name, depth=2)
    assert_well_formed(g)
    for n in flatten(g.nodes):
        slots = sorted(input_slots(n.params.get("call", {})))
        args = sorted(e.target_arg for e in incoming(g, n.id))
        assert slots == args, f"{n.id}: slots {slots} vs edges {args}"
        for e in incoming(g, n.id):
            src = next(s for s in flatten(g.nodes) if s.id == e.source)
            assert e.tensor_shape == src.output_shapes[e.source_output]


# --------------------------------------------------------------------------- #
# Model-specific expectations
# --------------------------------------------------------------------------- #


def test_resnet18_shapes_params_and_init():
    g = trace("resnet18", depth=1)
    assert sum(n.params.get("num_params", 0) for n in g.nodes) == 11_689_512  # torchvision's count
    assert [e.tensor_shape for e in incoming(g, "output")] == [[1, 1000]]
    layer2 = nodes_where(g, source_ref="layer2")[0]
    assert layer2.collapsed and layer2.output_shapes == [[1, 128, 28, 28]]

    g3 = trace("resnet18", depth=3)
    block = nodes_where(g3, source_ref="layer2.0")[0]
    assert block.params["class_path"] == "__user__.BasicBlock"
    # Canonical form: parameters that have defaults are keywords, even if passed positionally.
    assert block.params["init"] == {"args": [64, 128], "kwargs": {"stride": 2}}
    conv1 = nodes_where(g3, source_ref="layer2.0.conv1")[0]
    assert conv1.params["init"] == {
        "args": [64, 128, 3], "kwargs": {"stride": 2, "padding": 1, "bias": False}
    }
    assert conv1.params["attrs"]["bias"] is False
    downsample = nodes_where(g3, source_ref="layer2.0.downsample")[0]
    assert downsample.collapsed and downsample.output_shapes == [[1, 128, 28, 28]]
    assert not nodes_where(g3, source_ref="layer1.0.downsample")  # identity shortcut
    # The shared ReLU is called twice per block: two nodes, one module.
    assert len(nodes_where(g3, source_ref="layer1.0.relu")) == 2


def test_tiny_vit_ops_are_canonical():
    g = trace("tiny_vit", depth=4)  # blocks.0.attn internals expand at depth 4
    assert [e.tensor_shape for e in incoming(g, "output")] == [[2, 10]]
    targets = {n.params["target"] for n in nodes_where(g, type="op") if n.params["op"] == "get_attr"}
    assert targets == {"cls_token", "pos_embed"}

    softmax = nodes_where(g, label="softmax")
    assert len(softmax) == 2  # one per block
    assert softmax[0].params["call"] == {"args": [{"$input": "0"}], "kwargs": {"dim": -1}}
    assert softmax[0].params["op"] == "torch.nn.functional.softmax"

    reshape = next(n for n in nodes_where(g, label="reshape") if n.output_shapes == [[2, 17, 3, 4, 16]])
    assert reshape.params["call"]["args"] == [{"$input": "0"}, 2, 17, 3, 4, 16]
    cat = nodes_where(g, label="cat")[0]
    assert sorted(e.target_arg for e in incoming(g, cat.id)) == ["0.0", "0.1"]
    head_in = nodes_where(g, label="getitem", source_ref="line:59")[0]
    assert head_in.params["call"]["args"][1] == {"$tuple": [{"$slice": [None, None, None]}, 0]}


def test_mobilenet_grouped_conv_and_conditional_residual():
    g = trace("mobilenet", depth=4)
    dw = nodes_where(g, source_ref="blocks.0.conv.3")[0]
    assert dw.params["init"] == {
        "args": [96, 96, 3], "kwargs": {"stride": 2, "padding": 1, "groups": 96, "bias": False}
    }
    seq = nodes_where(g, source_ref="blocks.0.conv")[0]
    assert seq.params["init"]["args"][0] == {"$module": "blocks.0.conv.0"}
    adds = nodes_where(g, label="add")
    assert len(adds) == 1 and adds[0].output_shapes == [[1, 24, 16, 16]]  # only block 1 has use_res
    assert [e.tensor_shape for e in incoming(g, "output")] == [[1, 10]]


def test_lstm_tuple_outputs_use_source_output():
    g = trace("lstm")
    lstm = nodes_where(g, source_ref="lstm")[0]
    assert lstm.output_shapes == [[2, 7, 32], [1, 2, 32], [1, 2, 32]]  # out, h, c
    out_edges = sorted((e.source_output, tuple(e.tensor_shape)) for e in g.edges if e.source == lstm.id)
    assert out_edges == [(0, (2, 7, 32)), (1, (1, 2, 32))]  # c is unused
    assert not [n for n in nodes_where(g, label="getitem") if n.output_shapes == [[1, 2, 32]]]


def test_micro_argument_order_and_encodings():
    g = trace("micro")
    mul = next(n for n in nodes_where(g, label="mul") if n.params["call"]["args"][0] == {"$input": "0"}
               and n.params["call"]["args"][1] == {"$input": "1"} and n.input_shapes == [[3, 4], [3, 4]])
    assert sorted((e.source, e.target_arg) for e in incoming(g, mul.id)) == [("input", "0"), ("input", "1")]

    sub = nodes_where(g, label="sub")[0]
    assert sub.params == {"op": "operator.sub", "call": {"args": [2, {"$input": "1"}], "kwargs": {}}}

    cat = nodes_where(g, label="cat")[0]
    assert cat.params["call"] == {
        "args": [[{"$input": "0.0"}, {"$input": "0.1"}]], "kwargs": {"dim": 1}
    }
    sources = {e.target_arg: e.source for e in incoming(g, cat.id)}
    assert sources == {"0.0": mul.id, "0.1": sub.id}

    transpose = nodes_where(g, label="T")[0]
    assert transpose.params["op"] == "builtins.getattr" and transpose.output_shapes == [[4, 3]]
    out = nodes_where(g, id="output")[0]
    assert out.params["call"]["args"] == [{"$tuple": [{"$input": "0.0"}, {"$input": "0.1"}]}]
    assert {e.target_arg: e.tensor_shape for e in incoming(g, "output")} == {"0.0": [3], "0.1": [4, 3]}


# --------------------------------------------------------------------------- #
# Real torchvision models (skipped when torchvision is not installed)
# --------------------------------------------------------------------------- #

TORCHVISION_WRAPPER = """
import torch.nn as nn
from torchvision.models import {factory}


class Wrapped(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = {factory}()

    def forward(self, x):
        return self.net(x)
"""

TORCHVISION_FACTORIES = ["resnet18", "mobilenet_v3_small", "vit_b_16", "efficientnet_b0"]


@pytest.mark.parametrize("factory", TORCHVISION_FACTORIES)
@pytest.mark.parametrize("depth", [2, 4])
def test_torchvision_models_trace_identically(monkeypatch, factory, depth):
    pytest.importorskip("torchvision")
    code = TORCHVISION_WRAPPER.format(factory=factory)
    fx_graph = code_to_graph(code, "Wrapped", [1, 3, 224, 224], depth=depth)
    assert fx_graph.trace_info["method"] == "torch.fx", fx_graph.trace_info
    assert [e.tensor_shape for e in incoming(fx_graph, "output")] == [[1, 1000]]
    with monkeypatch.context() as m:
        m.setattr(engine, "_trace_fx", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("forced")))
        hook_graph = code_to_graph(code, "Wrapped", [1, 3, 224, 224], depth=depth)
    fx_nodes, fx_edges = canonical(fx_graph)
    hook_nodes, hook_edges = canonical(hook_graph)
    assert fx_nodes == hook_nodes, (
        f"only fx: {list(fx_nodes - hook_nodes)[:3]}\nonly hooks: {list(hook_nodes - fx_nodes)[:3]}"
    )
    assert fx_edges == hook_edges


def test_torchvision_resnet18_parameter_count():
    pytest.importorskip("torchvision")
    g = code_to_graph(TORCHVISION_WRAPPER.format(factory="resnet18"), "Wrapped", [1, 3, 224, 224], depth=1)
    assert [n.params["num_params"] for n in g.nodes if n.source_ref == "net"] == [11_689_512]


def test_torchvision_class_with_init_args():
    pytest.importorskip("torchvision")
    code = "from torchvision.models.resnet import ResNet, BasicBlock\n"
    g = code_to_graph(code, "ResNet", [1, 3, 64, 64], depth=1, init_args="BasicBlock, [2, 2, 2, 2], num_classes=10")
    assert [e.tensor_shape for e in incoming(g, "output")] == [[1, 10]]
    assert g.modules[""]["init"] == {
        "args": [{"$py": "torchvision.models.resnet.BasicBlock"}, [2, 2, 2, 2]],
        "kwargs": {"num_classes": 10},
    }
