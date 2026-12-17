"""HTTP-level tests for the FastAPI app."""

from __future__ import annotations

from fastapi.testclient import TestClient

from main import app
from tests.test_code_to_graph import RESIDUAL_CODE

client = TestClient(app)


def test_code_to_graph_ok():
    resp = client.post(
        "/api/code-to-graph",
        json={"code": RESIDUAL_CODE, "class_name": "ResidualBlock", "input_shape": [1, 16, 8, 8]},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["model_name"] == "ResidualBlock"
    assert {n["id"] for n in body["nodes"]} >= {"input", "output"}
    assert all("tensor_shape" in e for e in body["edges"])


def test_code_to_graph_syntax_error_is_400_with_traceback():
    resp = client.post(
        "/api/code-to-graph",
        json={"code": "def f(:\n", "class_name": "X", "input_shape": [1]},
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert detail["stage"] == "syntax"
    assert "<user_code>" in detail["traceback"]


def test_code_to_graph_runtime_error_is_400():
    code = "import torch.nn as nn\nclass M(nn.Module):\n    def forward(self, x):\n        raise ValueError('nope')\n"
    resp = client.post(
        "/api/code-to-graph", json={"code": code, "class_name": "M", "input_shape": [1, 2]}
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert detail["stage"] == "trace"
    assert "ValueError: nope" in detail["error"]
    assert 'File "<user_code>", line 4' in detail["traceback"]


def test_request_validation():
    resp = client.post(
        "/api/code-to-graph",
        json={"code": "x", "class_name": "1bad", "input_shape": [0], "depth": 0},
    )
    assert resp.status_code == 422


def test_phase3_stubs():
    graph = {"model_name": "M", "input_shape": [1], "nodes": [], "edges": []}
    assert client.post("/api/validate-shapes", json=graph).json() == {"valid": True, "errors": []}
    assert client.post("/api/graph-to-code", json=graph).json()["status"] == "not_implemented"


def test_health_reports_devices():
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["trace_devices"][0] == "meta"
