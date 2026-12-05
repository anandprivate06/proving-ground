"""Self-test of ``check_onnx`` in sandbox_run.py (ADR-0026 amendment 2). Runs at image build
time (Dockerfile) and from tests/test_sandbox_check_onnx.py when the sandbox packages are
installed. Builds small ONNX graphs with onnx.helper; loads no third-party file.

Usage: selftest_check_onnx.py [PATH_TO_sandbox_run.py]
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from onnx import TensorProto
from onnx import helper as h


def _load(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("sandbox_run", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _io(n_in: int = 47, n_out: int = 12) -> tuple[Any, Any]:
    x = h.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n_in])
    y = h.make_tensor_value_info("action", TensorProto.FLOAT, [1, n_out])
    return x, y


def _weight(name: str = "W") -> Any:
    return h.make_tensor(name, TensorProto.FLOAT, [47, 12], np.zeros(47 * 12, np.float32))


def _model(nodes: list[Any], inits: list[Any], **kw: Any) -> Any:
    x, y = _io(kw.pop("n_in", 47), kw.pop("n_out", 12))
    graph = h.make_graph(nodes, "g", [x], [y], inits)
    opsets = kw.pop("opsets", [h.make_opsetid("", 17)])
    return h.make_model(graph, opset_imports=opsets, **kw)


def cases() -> dict[str, tuple[Any, tuple[str, ...]]]:
    """name -> (model, accepted substrings of the rejection message; empty means accept)."""
    matmul = h.make_node("MatMul", ["obs", "W"], ["action"])
    sparse_vals = h.make_tensor("v", TensorProto.FLOAT, [1], [1.0])
    sparse_idx = h.make_tensor("i", TensorProto.INT64, [1], [0])
    sparse = h.make_sparse_tensor(sparse_vals, sparse_idx, [1, 12])
    sparse_init = _model([matmul], [_weight()])
    sparse_init.graph.sparse_initializer.append(h.make_sparse_tensor(sparse_vals, sparse_idx, [4]))
    # A valid ONNX Constant whose value is a sparse tensor (also not in the op allowlist).
    sparse_attr = _model(
        [
            h.make_node("MatMul", ["obs", "W"], ["m"]),
            h.make_node("Constant", [], ["c"], sparse_value=sparse),
            h.make_node("Add", ["m", "c"], ["action"]),
        ],
        [_weight()],
    )
    external = _model([matmul], [_weight()])
    external.graph.initializer[0].data_location = TensorProto.EXTERNAL
    return {
        "ok": (_model([matmul], [_weight()]), ()),
        "sparse_initializer": (sparse_init, ("graph has sparse initializers",)),
        "sparse_attribute": (sparse_attr, ("has a sparse tensor attribute",)),
        "custom_domain": (
            _model(
                [h.make_node("MatMul", ["obs", "W"], ["action"], domain="evil.ops")],
                [_weight()],
                opsets=[h.make_opsetid("", 17), h.make_opsetid("evil.ops", 1)],
            ),
            ("uses domain 'evil.ops'",),
        ),
        "op_not_allowed": (
            _model(
                [h.make_node("MatMul", ["obs", "W"], ["m"]), h.make_node("Sin", ["m"], ["action"])],
                [_weight()],
            ),
            ("op 'Sin' not in the allowlist",),
        ),
        # onnx.checker may reject it before our own rule does; either message is a rejection.
        "external_data": (external, ("uses external data", "stored externally")),
        "wrong_input_shape": (_model([matmul], [_weight()], n_in=48), ("shapes [[1, 48]]",)),
    }


def main(argv: list[str]) -> int:
    # No `assert` is used here, but refuse optimised mode anyway so nobody relies on it.
    if sys.flags.optimize:
        print("refusing to run under python -O/-OO", file=sys.stderr)
        return 1
    here = Path(__file__).resolve().parent
    sandbox = _load(Path(argv[1]) if len(argv) > 1 else here / "sandbox_run.py")
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, (model, expect) in cases().items():
            path = Path(tmp, f"{name}.onnx")
            path.write_bytes(model.SerializeToString())  # bypass onnx.save's own checks
            try:
                sandbox.check_onnx(path)
                outcome = None
            except SystemExit as exc:
                outcome = str(exc)
            except Exception as exc:  # the onnx checker itself may reject a malformed model
                outcome = f"{type(exc).__name__}: {exc}"
            if not expect:
                ok = outcome is None
            else:
                ok = outcome is not None and any(e in outcome for e in expect)
            print(f"{name}: {'ok' if ok else 'FAIL'} ({(outcome or 'accepted')[:100]})")
            if not ok:
                failures.append(name)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
