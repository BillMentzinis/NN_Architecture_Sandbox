"""Phase 3: shape validation (run in-process here; the API runs it in the sandbox)."""

from __future__ import annotations

import pytest

from engines.code_to_graph import code_to_graph
from engines.validate import validate_graph
from tests import test_inputs as hardening
from tests.models import MODELS
from tests.test_code_to_graph import CNN_CODE, flatten

CASES = [
    *[(name, s.code, s.class_name, s.input_shape, 3) for name, s in MODELS.items()],
    ("two_inputs", hardening.TWO_INPUTS, "Fuse", [[2, 8], [2, 8]], 1),
    ("setitem", hardening.SETITEM, "Assign", [2, 8], 1),
]


@pytest.mark.parametrize("name, code, class_name, inputs, depth", CASES, ids=[c[0] for c in CASES])
def test_traced_graphs_validate_with_identical_shapes(name, code, class_name, inputs, depth):
    graph = code_to_graph(code, class_name, inputs, depth=depth)
    report = validate_graph(graph)
    assert report["errors"] == [] and report["mismatches"] == [], report
    assert report["valid"] and report["device"] == "meta"
    leaves = [n for n in flatten(graph.nodes) if not n.children and n.type != "io"]
    assert {n.id for n in leaves} <= set(report["shapes"])


def _cnn():
    return code_to_graph(CNN_CODE, "SimpleCNN", [2, 3, 32, 32], depth=2)


def test_shape_error_is_reported_on_the_failing_node_only():
    graph = _cnn()
    graph.modules["fc"]["init"] = {"args": [32, 10], "kwargs": {}}  # expects 64 features
    report = validate_graph(graph)
    assert not report["valid"]
    assert [e["node_id"] for e in report["errors"]] == ["fc"]
    assert "shapes cannot be multiplied" in report["errors"][0]["message"]
    assert "pool" in report["shapes"] and "fc" not in report["shapes"]


def test_construction_error_points_at_the_module_node():
    graph = _cnn()
    graph.modules["fc"]["init"] = {"args": [64, -3], "kwargs": {}}
    report = validate_graph(graph)
    assert [e["node_id"] for e in report["errors"]] == ["fc"]
    assert report["errors"][0]["message"].startswith("Building module 'fc' failed")


def test_stale_stored_shapes_are_reported_as_mismatches():
    graph = _cnn()
    fc = next(n for n in flatten(graph.nodes) if n.id == "fc")
    fc.output_shapes = [[2, 11]]
    report = validate_graph(graph)
    assert report["errors"] == []
    assert report["mismatches"] == [{"node_id": "fc", "expected": [[2, 11]], "actual": [[2, 10]]}]
    assert report["valid"] is False
