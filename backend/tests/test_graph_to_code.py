"""Phase 3: graph -> code.

The central check is a round trip: trace a model, generate code from the graph, load the
original model's weights into the generated one (``strict=True``), run both on the same
inputs, and require identical outputs; then trace the generated code again and require
the same dataflow.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import pytest
import torch

from engines import code_to_graph as engine
from engines.code_to_graph import InputSpec, _make_input, code_to_graph
from engines.graph_to_code import CodegenError, graph_to_code, user_definitions
from schemas.ir import GraphIR
from tests import test_inputs as hardening
from tests.models import MODELS
from tests.test_code_to_graph import CNN_CODE, flatten
from tests.test_models import TORCHVISION_WRAPPER

HEADER = "import torch\nimport torch.nn as nn\n\n"

EXTRA = {
    "transformer_encoder": HEADER + """
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.TransformerEncoderLayer(16, 4, 32, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, x):
        return self.enc(x)
""",
    "ordered_and_attached": HEADER + """
from collections import OrderedDict
from torchvision.models import resnet18


class Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = resnet18()
        self.net.fc = nn.Linear(512, 8)
        self.head = nn.Sequential(OrderedDict([("act", nn.ReLU()), ("out", nn.Linear(8, 3))]))

    def forward(self, x):
        return self.head(self.net(x))
""",
    "factories_dicts_chunks": HEADER + """
class Mixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 16)
        self.register_buffer("offset", torch.zeros(8))

    def forward(self, x):
        pos = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)
        a, b = self.proj(x + pos - self.offset).chunk(2, dim=-1)
        return {"gate": torch.sigmoid(a), "value": b * 2}
""",
}

# (id, code, class name, inputs, init_args, depths)
CASES: list[tuple[str, str, str, Any, str, list[int]]] = [
    *[(name, s.code, s.class_name, s.input_shape, "", [1, 2, 3, 4]) for name, s in MODELS.items()],
    ("cnn", CNN_CODE, "SimpleCNN", [2, 3, 32, 32], "", [1, 2]),
    ("two_inputs", hardening.TWO_INPUTS, "Fuse", [[2, 8], [2, 8]], "", [1]),
    ("mask_unused", hardening.OPTIONAL_MASK, "Masked", [2, 8], "", [1]),
    ("mask_given", hardening.OPTIONAL_MASK, "Masked", [[2, 8], [2, 8]], "", [1]),
    ("init_args", hardening.NEEDS_ARGS, "Head", [2, 8], "7, act=nn.GELU", [1, 2]),
    ("setitem", hardening.SETITEM, "Assign", [2, 8], "", [1]),
    *[(name, code, code.split("class ")[-1].split("(")[0], shape, "", [1, 2])
      for name, code, shape in [
          ("transformer_encoder", EXTRA["transformer_encoder"], [2, 5, 16]),
          ("factories_dicts_chunks", EXTRA["factories_dicts_chunks"], [2, 8]),
      ]],
]
TORCHVISION_CASES = [
    ("ordered_and_attached", EXTRA["ordered_and_attached"], "Transfer", [1, 3, 64, 64], "", [1, 2, 3]),
    *[(f, TORCHVISION_WRAPPER.format(factory=f), "Wrapped", [1, 3, 224, 224], "", [1, 2, 4])
      for f in ["resnet18", "mobilenet_v3_small", "vit_b_16", "efficientnet_b0"]],
    ("torchvision_ResNet_class", "from torchvision.models.resnet import ResNet, BasicBlock\n", "ResNet",
     [1, 3, 64, 64], "BasicBlock, [2, 2, 2, 2], num_classes=10", [1, 3]),
]


def _flat(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in _flat(v)]
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in _flat(v)]
    return []


def live_dataflow(g: GraphIR) -> tuple[Counter, Counter]:
    """Leaf dataflow reachable from the output, independent of ids / lines / containers."""
    leaves = {n.id: n for n in flatten(g.nodes) if not n.children}
    incoming: dict[str, list] = {}
    for e in g.edges:
        incoming.setdefault(e.target, []).append(e)
    live, stack = set(), ["output"]
    while stack:
        nid = stack.pop()
        if nid not in live:
            live.add(nid)
            stack.extend(e.source for e in incoming.get(nid, []))
    key = {
        nid: (n.type, n.label, n.source_ref if n.type in ("module", "primitive") else None,
              json.dumps(n.params, sort_keys=True), json.dumps(n.output_shapes))
        for nid, n in leaves.items()
    }
    nodes = Counter(key[nid] for nid in live)
    edges = Counter(
        (key[e.source], e.source_output, key[e.target], e.target_arg)
        for e in g.edges if e.target in live
    )
    return nodes, edges


def round_trip(code: str, class_name: str, inputs: Any, depth: int, init_args: str = ""):
    graph = code_to_graph(code, class_name, inputs, depth=depth, init_args=init_args)
    result = graph_to_code(graph)

    namespace = engine._load_namespace(code)
    torch.manual_seed(0)
    original = engine._instantiate(namespace[class_name], "cpu", engine._compile_init_args(init_args), namespace)
    generated_ns: dict[str, Any] = {"__name__": "nn_sandbox_generated"}
    exec(compile(result.code, "<generated>", "exec"), generated_ns)
    generated = generated_ns[result.class_name]().eval()
    generated.load_state_dict(original.state_dict(), strict=True)

    specs = [InputSpec(i.shape, i.dtype, i.name) for i in graph.inputs]
    torch.manual_seed(1)
    xs = [_make_input(s, "cpu") for s in specs]
    with torch.no_grad():
        expected, actual = original(*xs), generated(*xs)
    assert type(expected) is type(actual)
    exp, act = _flat(expected), _flat(actual)
    assert len(exp) == len(act) > 0
    for a, b in zip(exp, act):
        assert a.shape == b.shape and torch.allclose(a, b, atol=1e-5, rtol=1e-4)

    retraced = code_to_graph(result.code, result.class_name, [i.model_dump() for i in graph.inputs], depth=depth)
    assert live_dataflow(retraced) == live_dataflow(graph)
    return graph, result


def _params(cases):
    return [pytest.param(*c[:5], d, id=f"{c[0]}-d{d}") for c in cases for d in c[5]]


@pytest.mark.parametrize("name, code, class_name, inputs, init_args, depth", _params(CASES))
def test_round_trip(name, code, class_name, inputs, init_args, depth):
    round_trip(code, class_name, inputs, depth, init_args)


@pytest.mark.parametrize("name, code, class_name, inputs, init_args, depth", _params(TORCHVISION_CASES))
def test_round_trip_torchvision(name, code, class_name, inputs, init_args, depth):
    pytest.importorskip("torchvision")
    round_trip(code, class_name, inputs, depth, init_args)


# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #

GOLDEN_CNN = '''# Generated by NN Architecture Sandbox (graph -> code).
import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """Generated from 'SimpleCNN' (depth 2, traced with torch.fx)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        features = self.features(x)       # [2, 64, 8, 8]
        pool = self.pool(features)        # [2, 64, 1, 1]
        flatten = torch.flatten(pool, 1)  # [2, 64]
        fc = self.fc(flatten)             # [2, 10]
        return fc
'''


def test_golden_simple_cnn():
    graph = code_to_graph(CNN_CODE, "SimpleCNN", [2, 3, 32, 32], depth=2)
    assert graph_to_code(graph).code == GOLDEN_CNN


def test_multi_output_and_mutation_render_readably():
    g = code_to_graph(MODELS["lstm"].code, "LSTMClassifier", [2, 7, 16])
    code = graph_to_code(g).code
    assert "lstm = self.lstm(x)" in code
    assert "lstm[0][:, -1]" in code and "lstm[1][0][-1]" in code

    g = code_to_graph(hardening.SETITEM, "Assign", [2, 8])
    code = graph_to_code(g).code
    assert "setitem = fc" in code and "setitem[:, 0] = 0" in code


def test_snippet_filter_keeps_definitions_and_drops_scripts():
    source = (
        "import torch\nimport torch.nn as nn\n\nWIDTH = 8\n\n\ndef helper(x):\n    return x\n\n\n"
        "class Block(nn.Module):\n    pass\n\n\n@torch.no_grad()\nclass Net(nn.Module):\n    pass\n\n\n"
        "model = Net()\nprint(model)\n"
    )
    kept = user_definitions(source, "Net")
    assert "import torch\nimport torch.nn as nn" in kept
    assert "WIDTH = 8" in kept and "def helper" in kept and "class Block" in kept
    assert "class Net" not in kept and "@torch.no_grad" not in kept
    assert "model = Net()" not in kept and "print" not in kept


def test_input_device_is_not_baked_in():
    g = code_to_graph(EXTRA["factories_dicts_chunks"], "Mixed", [2, 8])
    code = graph_to_code(g).code
    assert "device=x.device" in code and "meta" not in code


# --------------------------------------------------------------------------- #
# Errors and warnings
# --------------------------------------------------------------------------- #


def test_unreproducible_constructor_names_the_module():
    g = code_to_graph(CNN_CODE, "SimpleCNN", [2, 3, 32, 32], depth=1)
    g.modules["fc"]["init"] = {"args": [{"$repr": "<weird object>"}], "kwargs": {}}
    with pytest.raises(CodegenError) as info:
        graph_to_code(g)
    assert "<weird object>" in info.value.message
    assert info.value.node_id == "fc"


def test_missing_output_and_unconnected_inputs():
    g = code_to_graph(CNN_CODE, "SimpleCNN", [2, 3, 32, 32], depth=1)
    broken = g.model_copy(deep=True)
    broken.edges = [e for e in broken.edges if e.target != "fc"]
    with pytest.raises(CodegenError) as info:
        graph_to_code(broken)
    assert info.value.node_id == "fc" and "not connected" in info.value.message

    empty = GraphIR(model_name="M", inputs=[], nodes=[], edges=[])
    with pytest.raises(CodegenError, match="no output node"):
        graph_to_code(empty)


def test_hook_traced_graphs_warn_about_fixed_control_flow():
    from tests.test_code_to_graph import DATA_DEPENDENT_CODE

    g = code_to_graph(DATA_DEPENDENT_CODE, "Gated", [4, 8])
    result = graph_to_code(g)
    assert any("control flow is fixed" in w for w in result.warnings)
    assert any("never used" in w for w in result.warnings)  # the `h.sum() > -1e9` condition
