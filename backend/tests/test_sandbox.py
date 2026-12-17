"""The sandbox worker: results, errors, timeouts and crashes, with recovery."""

from __future__ import annotations

import time

import pytest

from engines.code_to_graph import CodeToGraphError
from engines.sandbox import TraceWorker
from tests.test_code_to_graph import RESIDUAL_CODE

TIMEOUT_S = 4.0

OK_REQUEST = {"code": RESIDUAL_CODE, "class_name": "ResidualBlock", "input_shape": [1, 16, 8, 8]}

INFINITE_LOOP = """
import torch.nn as nn

class Spin(nn.Module):
    def forward(self, x):
        while True:
            pass
"""

HARD_EXIT = """
import os
os._exit(3)
"""


@pytest.fixture(scope="module")
def worker():
    w = TraceWorker(timeout_s=TIMEOUT_S)
    yield w
    w.close()


def test_runs_in_a_separate_process(worker):
    import os

    graph = worker.run(**OK_REQUEST)
    assert graph["model_name"] == "ResidualBlock"
    assert worker.pid is not None and worker.pid != os.getpid()


def test_user_errors_pass_through(worker):
    with pytest.raises(CodeToGraphError) as info:
        worker.run(code="def f(:\n", class_name="X", input_shape=[1])
    assert info.value.stage == "syntax"
    assert "<user_code>" in info.value.traceback


def test_infinite_loop_times_out_and_worker_recovers(worker):
    old_pid = worker.pid
    start = time.monotonic()
    with pytest.raises(CodeToGraphError) as info:
        worker.run(code=INFINITE_LOOP, class_name="Spin", input_shape=[1, 2])
    elapsed = time.monotonic() - start
    assert info.value.stage == "timeout"
    assert TIMEOUT_S <= elapsed < TIMEOUT_S + 5
    assert worker.pid != old_pid  # replacement already started
    assert worker.run(**OK_REQUEST)["model_name"] == "ResidualBlock"


def test_hard_exit_is_reported_as_crash_and_worker_recovers(worker):
    with pytest.raises(CodeToGraphError) as info:
        worker.run(code=HARD_EXIT, class_name="X", input_shape=[1])
    assert info.value.stage == "crash"
    assert "exit code 3" in info.value.message
    assert worker.run(**OK_REQUEST)["model_name"] == "ResidualBlock"


def test_global_state_changes_do_not_leak_into_the_server(worker):
    import torch

    code = (
        "import torch, torch.nn as nn\n"
        "torch.set_default_dtype(torch.float64)\n"
        "class M(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x\n"
    )
    worker.run(code=code, class_name="M", input_shape=[2])
    assert torch.get_default_dtype() == torch.float32
