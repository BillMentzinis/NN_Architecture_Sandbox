"""Tests for the Code -> Graph engine (Phase 2)."""

from __future__ import annotations

import pytest

from engines import code_to_graph as engine
from engines.code_to_graph import CodeToGraphError, code_to_graph
from schemas.ir import GraphIR, IRNode

CNN_CODE = """
import torch
import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
"""

RESIDUAL_CODE = """
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, ch=16):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.BatchNorm2d(ch),
            nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )

    def forward(self, x):
        out = x + self.block(x)
        return torch.relu(out)
"""

# Shape-dependent branch: torch.fx cannot trace it, but meta tensors can run it.
DYNAMIC_SHAPE_CODE = """
import torch
import torch.nn as nn

class DynamicNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.conv(x)
        if x.shape[-1] > 16:
            x = self.pool(x)
        return torch.relu(x)
"""

# Value-dependent branch: needs real tensors (cuda or cpu).
DATA_DEPENDENT_CODE = """
import torch
import torch.nn as nn

class Gated(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 8)
        self.b = nn.Linear(8, 4)

    def forward(self, x):
        h = self.a(x)
        if h.sum() > -1e9:
            h = h * 2
        return self.b(h)
"""


def flatten(nodes: list[IRNode]) -> list[IRNode]:
    out = []
    for n in nodes:
        out.append(n)
        out.extend(flatten(n.children))
    return out


def by_ref(graph: GraphIR, ref: str) -> IRNode:
    matches = [n for n in flatten(graph.nodes) if n.source_ref == ref]
    assert len(matches) == 1, f"expected one node for {ref}, got {matches}"
    return matches[0]


def assert_well_formed(graph: GraphIR) -> None:
    """Every edge connects existing leaf nodes; ids are unique; JSON round-trips."""
    all_nodes = flatten(graph.nodes)
    ids = [n.id for n in all_nodes]
    assert len(ids) == len(set(ids)), "node ids must be unique"
    leaf_ids = {n.id for n in all_nodes if not n.children}
    for e in graph.edges:
        assert e.source in leaf_ids and e.target in leaf_ids, e
    io_ids = {n.id for n in graph.nodes if n.type == "io"}
    expected_inputs = {"input"} | {f"input_{i}" for i in range(1, len(graph.inputs))}
    assert io_ids == expected_inputs | {"output"}
    assert GraphIR.model_validate_json(graph.model_dump_json()) == graph


def incoming(graph: GraphIR, node_id: str):
    return [e for e in graph.edges if e.target == node_id]


def outgoing(graph: GraphIR, node_id: str):
    return [e for e in graph.edges if e.source == node_id]


# --------------------------------------------------------------------------- #
# 4-layer CNN
# --------------------------------------------------------------------------- #


def test_cnn_graph_shapes_and_hierarchy():
    g = code_to_graph(CNN_CODE, "SimpleCNN", [2, 3, 32, 32], depth=2)
    assert_well_formed(g)
    assert g.model_name == "SimpleCNN"
    assert [(i.name, i.shape, i.dtype) for i in g.inputs] == [("x", [2, 3, 32, 32], "float32")]
    assert g.modules[""]["init"] == {"args": [], "kwargs": {}}
    inp = g.nodes[0]
    assert (inp.id, inp.label, inp.params) == ("input", "x", {"name": "x", "index": 0, "dtype": "float32"})
    assert g.trace_info["method"] == "torch.fx"
    assert g.trace_info["device"] == "meta"

    # `features` is an expanded container holding its six layers.
    features = by_ref(g, "features")
    assert features.type == "module" and not features.collapsed
    assert [c.label for c in features.children] == ["Conv2d", "ReLU"] * 3
    assert features.input_shapes == [[2, 3, 32, 32]]
    assert features.output_shapes == [[2, 64, 8, 8]]

    conv0 = by_ref(g, "features.0")
    assert conv0.type == "primitive"
    assert conv0.params["class_path"] == "torch.nn.Conv2d"
    assert conv0.params["init"] == {"args": [3, 16, 3], "kwargs": {"padding": 1}}
    assert conv0.params["attrs"]["out_channels"] == 16 and conv0.params["attrs"]["bias"] is True
    assert conv0.params["call"] == {"args": [{"$input": "0"}], "kwargs": {}}
    assert conv0.params["num_params"] == 3 * 16 * 9 + 16
    # Sequential's children are referenced by qualified name.
    assert features.params["init"]["args"][:2] == [{"$module": "features.0"}, {"$module": "features.1"}]
    assert conv0.output_shapes == [[2, 16, 32, 32]]
    assert by_ref(g, "features.2").output_shapes == [[2, 32, 16, 16]]
    assert by_ref(g, "features.4").output_shapes == [[2, 64, 8, 8]]
    assert by_ref(g, "pool").output_shapes == [[2, 64, 1, 1]]
    fc = by_ref(g, "fc")
    assert fc.input_shapes == [[2, 64]] and fc.output_shapes == [[2, 10]]

    flat = [n for n in flatten(g.nodes) if n.type == "op"]
    assert [n.label for n in flat] == ["flatten"]
    assert flat[0].source_ref == "line:19"
    assert flat[0].params == {
        "op": "torch.flatten",
        "call": {"args": [{"$input": "0"}, 1], "kwargs": {}},
    }

    # Linear chain: input -> 6 layers -> pool -> flatten -> fc -> output.
    assert len(g.edges) == 10
    assert [e.tensor_shape for e in outgoing(g, "input")] == [[2, 3, 32, 32]]
    assert [e.tensor_shape for e in incoming(g, "output")] == [[2, 10]]
    assert [e.tensor_shape for e in incoming(g, flat[0].id)] == [[2, 64, 1, 1]]


def test_cnn_depth_one_collapses_sequential():
    g = code_to_graph(CNN_CODE, "SimpleCNN", [1, 3, 32, 32], depth=1)
    assert_well_formed(g)
    features = by_ref(g, "features")
    assert features.type == "module"
    assert features.collapsed and features.children == []
    assert features.output_shapes == [[1, 64, 8, 8]]
    assert [n.label for n in g.nodes] == [
        "x", "Sequential", "AdaptiveAvgPool2d", "flatten", "Linear", "output"
    ]


# --------------------------------------------------------------------------- #
# Residual skip connection
# --------------------------------------------------------------------------- #


def _check_residual(g: GraphIR) -> None:
    assert_well_formed(g)
    shape = [1, 16, 8, 8]

    # The input fans out to the block and to the skip-add.
    adds = [n for n in flatten(g.nodes) if n.type == "op" and "add" in n.label]
    assert len(adds) == 1
    add = adds[0]
    sources = sorted(e.source for e in incoming(g, add.id))
    last_conv = by_ref(g, "block.3")
    assert sources == sorted(["input", last_conv.id])
    assert all(e.tensor_shape == shape for e in incoming(g, add.id))
    assert add.input_shapes == [shape, shape] and add.output_shapes == [shape]
    assert {e.target for e in outgoing(g, "input")} == {by_ref(g, "block.0").id, add.id}

    block = by_ref(g, "block")
    assert [c.label for c in block.children] == ["Conv2d", "BatchNorm2d", "ReLU", "Conv2d"]
    assert block.input_shapes == [shape] and block.output_shapes == [shape]
    assert [e.tensor_shape for e in incoming(g, "output")] == [shape]


def test_residual_block_fx():
    g = code_to_graph(RESIDUAL_CODE, "ResidualBlock", [1, 16, 8, 8], depth=2)
    assert g.trace_info["method"] == "torch.fx"
    _check_residual(g)


def test_residual_block_hook_fallback_matches(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("forced fx failure")

    monkeypatch.setattr(engine, "_trace_fx", boom)
    g = code_to_graph(RESIDUAL_CODE, "ResidualBlock", [1, 16, 8, 8], depth=2)
    assert g.trace_info["method"] == "forward_hooks"
    assert "forced fx failure" in g.trace_info["warnings"][0]
    _check_residual(g)


# --------------------------------------------------------------------------- #
# Fallbacks
# --------------------------------------------------------------------------- #


def test_dynamic_control_flow_falls_back_to_hooks_on_meta():
    g = code_to_graph(DYNAMIC_SHAPE_CODE, "DynamicNet", [1, 3, 32, 32], depth=2)
    assert_well_formed(g)
    assert g.trace_info["method"] == "forward_hooks"
    assert g.trace_info["device"] == "meta"
    assert by_ref(g, "pool").output_shapes == [[1, 8, 16, 16]]
    relu = [n for n in g.nodes if n.label == "relu"]
    assert len(relu) == 1 and relu[0].source_ref == "line:15"
    assert [e.source for e in incoming(g, "output")] == [relu[0].id]


def test_data_dependent_control_flow_uses_real_device():
    g = code_to_graph(DATA_DEPENDENT_CODE, "Gated", [4, 8], depth=2)
    assert_well_formed(g)
    assert g.trace_info["device"] in ("cuda", "cpu")
    assert g.trace_info["method"] == "forward_hooks"
    assert by_ref(g, "b").output_shapes == [[4, 4]]
    mul = [n for n in g.nodes if n.label == "mul"]
    assert len(mul) == 1
    assert [e.source for e in incoming(g, mul[0].id)] == [by_ref(g, "a").id]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


def test_syntax_error():
    with pytest.raises(CodeToGraphError) as info:
        code_to_graph("class Broken(:\n    pass\n", "Broken", [1, 3], depth=1)
    assert info.value.stage == "syntax"
    assert "line 1" in info.value.message
    assert "<user_code>" in info.value.traceback


def test_missing_class_lists_candidates():
    with pytest.raises(CodeToGraphError) as info:
        code_to_graph(CNN_CODE, "Nope", [1, 3, 32, 32])
    assert info.value.stage == "load"
    assert "SimpleCNN" in info.value.message


def test_runtime_shape_mismatch_points_at_user_line():
    with pytest.raises(CodeToGraphError) as info:
        code_to_graph(CNN_CODE, "SimpleCNN", [1, 4, 32, 32])  # 4 channels into Conv2d(3, ...)
    assert info.value.stage == "trace"
    assert 'File "<user_code>", line 17' in info.value.traceback
