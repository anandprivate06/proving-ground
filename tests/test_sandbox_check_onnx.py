"""The sandbox ONNX structural check rejects sparse tensors, custom domains, ops outside the
allowlist, external data and wrong shapes (ADR-0026 amendment 2).

Needs the sandbox packages (onnx, onnxruntime, mujoco, PyYAML, defusedxml), which are not
dependencies of this package, so it is skipped unless they are installed. The same self-test
also runs when the sandbox image is built (scripts/sandbox/biped_ref_a/Dockerfile)."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

SANDBOX = Path(__file__).resolve().parents[1] / "scripts" / "sandbox" / "biped_ref_a"


def test_check_onnx_selftest() -> None:
    for module in ("onnx", "onnxruntime", "mujoco", "yaml", "defusedxml"):
        pytest.importorskip(module)
    selftest = runpy.run_path(str(SANDBOX / "selftest_check_onnx.py"))
    assert selftest["main"](["selftest", str(SANDBOX / "sandbox_run.py")]) == 0
