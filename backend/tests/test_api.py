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


def test_inputs_with_dtypes_and_init_args():
    code = """
import torch.nn as nn

class M(nn.Module):
    def __init__(self, vocab, dim=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)

    def forward(self, ids, mask):
        return self.emb(ids) * mask.unsqueeze(-1)
"""
    resp = client.post(
        "/api/code-to-graph",
        json={
            "code": code,
            "class_name": "M",
            "inputs": [{"shape": [2, 5], "dtype": "int64"}, {"shape": [2, 5], "dtype": "bool"}],
            "init_args": "100, dim=16",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["inputs"] == [
        {"name": "ids", "shape": [2, 5], "dtype": "int64"},
        {"name": "mask", "shape": [2, 5], "dtype": "bool"},
    ]
    assert body["modules"][""]["init"] == {"args": [100], "kwargs": {"dim": 16}}
    assert [e["tensor_shape"] for e in body["edges"] if e["target"] == "output"] == [[2, 5, 16]]


def test_exactly_one_input_form():
    base = {"code": "x", "class_name": "M"}
    both = {**base, "input_shape": [1], "inputs": [{"shape": [1]}]}
    assert client.post("/api/code-to-graph", json=both).status_code == 422
    assert client.post("/api/code-to-graph", json=base).status_code == 422
    bad_dtype = {**base, "inputs": [{"shape": [1], "dtype": "complex64"}]}
    assert client.post("/api/code-to-graph", json=bad_dtype).status_code == 422


def test_request_validation():
    resp = client.post(
        "/api/code-to-graph",
        json={"code": "x", "class_name": "1bad", "input_shape": [0], "depth": 0},
    )
    assert resp.status_code == 422


def test_trace_generate_and_validate():
    traced = client.post(
        "/api/code-to-graph",
        json={"code": RESIDUAL_CODE, "class_name": "ResidualBlock", "input_shape": [1, 16, 8, 8]},
    ).json()

    generated = client.post("/api/graph-to-code", json=traced)
    assert generated.status_code == 200, generated.text
    body = generated.json()
    assert body["class_name"] == "ResidualBlock"
    assert "class ResidualBlock(nn.Module):" in body["code"]
    compile(body["code"], "<generated>", "exec")

    report = client.post("/api/validate-shapes", json=traced).json()
    assert report["valid"] is True and report["errors"] == [] and report["mismatches"] == []
    assert report["shapes"]["add"] == [[1, 16, 8, 8]]


def test_codegen_errors_are_400_and_validation_reports_them():
    graph = {"model_name": "M", "inputs": [{"name": "x", "shape": [1]}], "nodes": [], "edges": []}
    resp = client.post("/api/graph-to-code", json=graph)
    assert resp.status_code == 400
    assert resp.json()["detail"]["stage"] == "codegen"
    report = client.post("/api/validate-shapes", json=graph).json()
    assert report["valid"] is False and "no output node" in report["errors"][0]["message"]


def test_health_reports_devices():
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["trace_devices"][0] == "meta"
