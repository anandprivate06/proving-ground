"""``open-biped-ref-a``: a real, trained, simulation-only reference policy (ADR-0026 amendment 3).

A 12-joint legs-only biped locomotion policy (47 observations, 12 actions, 50 Hz), converted to
ONNX from a third-party TorchScript file inside the network-less sandbox of ADR-0026 amendment 2.
Its source and licence are recorded in ``THIRD_PARTY_NOTICES.md`` and ADR-0026; the code uses
only the neutral name. It runs against the ``mujoco-open-biped`` environment
(:mod:`provingground.envs.open_biped`) and the ``open-biped-locomotion`` suite. Results are
simulation facts under demo settings [VALIDATE], not claims about any physical robot.

Weights are **never vendored and never unpickled**:

- they come from a local file (``weights=`` or the ``PG_OPEN_BIPED_REF_A_ONNX`` environment
  variable) or from the pinned release URL, which is **[TBD]** until the founder approves the
  release asset; until then only the local path works;
- whatever the source, the bytes are read once, size-capped, refused if they look like a pickle
  or zip (TorchScript) archive, and checked against the pinned sha256, failing closed;
- a downloaded file is written atomically to the user cache directory and re-checked on every
  load;
- before inference the ONNX graph passes the same structural check as the sandbox: no external
  or sparse data, no training info, default op domain only, an op allowlist, no subgraphs or
  local functions, input ``[1, 47]`` and output ``[1, 12]``;
- the session is built from the verified bytes, never re-read from disk.

Policy-side state (the gait clock, the velocity command taken from the environment observation
and the last action) lives in :class:`GaitClockObservationBuilder`, plugged into
:class:`~provingground.adapters.reference_policy.ReferencePolicyAgent` through its
``observation_builder`` hook. ``onnx`` and ``onnxruntime`` come from the optional extra
``reference`` and are imported only when a policy is loaded; everything else here is stdlib.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import os
import sys
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from provingground.adapters.reference_policy import ReferencePolicyAgent, ReferencePolicySpec

NAME = "open-biped-ref-a"
OBS_LEN = 47
ACTION_LEN = 12
CONTROL_HZ = 50.0
WEIGHTS_LICENCE = "Apache-2.0"
WEIGHTS_SHA256 = "060550f33af05e19694feb731a153f32b15954d23b38b62b02636fe721b72d5f"
"""Host-computed sha256 of the ONNX file from sandbox run 47559418082 (main ``a8c6200a``)."""
RELEASE_URL: str | None = None
"""Pinned download URL of the release asset: **[TBD]**, set only after the founder approves the
release (ADR-0026 amendment 2 checklist). While it is ``None`` there is no download."""
WEIGHTS_SOURCE = RELEASE_URL or (
    "https://github.com/anandprivate06/proving-ground/releases (open-biped-ref-a.onnx, [TBD])"
)
MAX_WEIGHTS_BYTES = 5_000_000
"""Size cap, the sandbox's ``ONNX_MAX_BYTES`` (a resource cap [VALIDATE])."""
WEIGHTS_ENV = "PG_OPEN_BIPED_REF_A_ONNX"
CACHE_ENV = "PG_CACHE_DIR"
OP_ALLOWLIST = frozenset({"Gemm", "MatMul", "Add", "Elu"})
"""What an MLP actor exports to; the sandbox allowlist (the pinned file uses Gemm and Elu)."""
DOWNLOAD_TIMEOUT_S = 60.0  # a resource cap [VALIDATE]

# -- environment observation layout (``mujoco-open-biped``), half-open index ranges ----------------
ENV_OBS_LEN = 33
ENV_GRAVITY = (0, 3)  # gravity direction in the trunk frame (unit vector)
ENV_ANG_VEL = (3, 6)  # trunk angular velocity, rad/s (gyro)
ENV_COMMAND = (6, 9)  # commanded forward m/s, lateral m/s, yaw rad/s (the task, from the suite)
ENV_Q = (9, 21)  # joint position minus the default angle, rad
ENV_QD = (21, 33)  # joint velocity, rad/s

# -- policy observation scales: ``normalization`` in the pinned upstream ``envs/T1.yaml`` ---------
SCALE_GRAVITY = 1.0
SCALE_LIN_VEL = 1.0
SCALE_ANG_VEL = 1.0
SCALE_DOF_POS = 1.0
SCALE_DOF_VEL = 0.1
ACTION_CLIP = 1.0  # ``normalization.clip_actions``
GAIT_FREQUENCY_RANGE_HZ = (1.0, 2.0)  # ``commands.gait_frequency`` (the training range)
DEFAULT_GAIT_FREQUENCY_HZ = sum(GAIT_FREQUENCY_RANGE_HZ) / 2
"""The mean of the training range, as in the sandbox run and the upstream sim-to-sim script."""

_PICKLE_OR_ZIP = (b"PK\x03\x04", b"PK\x05\x06", b"\x80")
_REFUSED_SUFFIXES = frozenset({".pt", ".pth", ".pkl", ".pickle", ".zip", ".ckpt", ".bin"})


class WeightsError(ValueError):
    """The weights are unavailable, oversized, of the wrong kind, or fail the hash or structure
    check. Nothing is loaded when this is raised (fail closed)."""


def spec(*, sha256: str = WEIGHTS_SHA256, source: str = WEIGHTS_SOURCE) -> ReferencePolicySpec:
    """The ``open-biped-ref-a`` spec; ``sha256``/``source`` differ only in tests."""
    return ReferencePolicySpec(
        name=NAME,
        obs_len=OBS_LEN,
        action_len=ACTION_LEN,
        control_hz=CONTROL_HZ,
        mock=False,
        licence=WEIGHTS_LICENCE,
        source=source,
        sha256=sha256,
    )


# -- observation builder ----------------------------------------------------------------------
class GaitClockObservationBuilder:
    """Builds the 47-entry policy observation from the 33-entry environment observation.

    Layout (ADR-0026 amendment 1): 0-2 gravity, 3-5 angular velocity, 6-8 command, 9-10
    ``cos``/``sin`` of 2*pi*phase, 11-22 joint position minus default, 23-34 joint velocity
    x 0.1, 35-46 last action. The gait clock runs only while the command is non-zero (zero
    command: frequency 0, clock entries 0, as in the sandbox's "stand"); it starts at phase 0 on
    :meth:`reset` and advances by ``frequency / 50`` after each built observation. On a
    fallback step for a non-finite environment observation :meth:`build` is not called, so the
    clock pauses for that step (the zero action is still recorded as the last action).
    """

    input_len = ENV_OBS_LEN
    output_len = OBS_LEN

    def __init__(self, gait_frequency_hz: float = DEFAULT_GAIT_FREQUENCY_HZ) -> None:
        low, high = GAIT_FREQUENCY_RANGE_HZ
        ok = isinstance(gait_frequency_hz, int | float) and not isinstance(gait_frequency_hz, bool)
        if not ok or not low <= gait_frequency_hz <= high:
            raise ValueError(
                f"gait_frequency_hz must be a number in the training range {low}-{high}"
            )
        self.gait_frequency_hz = float(gait_frequency_hz)
        self.phase = 0.0
        self.last_action = [0.0] * ACTION_LEN

    def reset(self, seed: int) -> None:
        self.phase = 0.0
        self.last_action = [0.0] * ACTION_LEN

    def build(self, observation: Sequence[float]) -> list[float]:
        o = [float(v) for v in observation]
        if len(o) != ENV_OBS_LEN:
            raise ValueError(f"expected {ENV_OBS_LEN} environment entries, got {len(o)}")
        command = o[ENV_COMMAND[0] : ENV_COMMAND[1]]
        frequency = self.gait_frequency_hz if any(c != 0.0 for c in command) else 0.0
        clock = (
            [math.cos(2 * math.pi * self.phase), math.sin(2 * math.pi * self.phase)]
            if frequency > 1.0e-8
            else [0.0, 0.0]
        )
        out = (
            [v * SCALE_GRAVITY for v in o[ENV_GRAVITY[0] : ENV_GRAVITY[1]]]
            + [v * SCALE_ANG_VEL for v in o[ENV_ANG_VEL[0] : ENV_ANG_VEL[1]]]
            + [command[0] * SCALE_LIN_VEL, command[1] * SCALE_LIN_VEL, command[2] * SCALE_ANG_VEL]
            + clock
            + [v * SCALE_DOF_POS for v in o[ENV_Q[0] : ENV_Q[1]]]
            + [v * SCALE_DOF_VEL for v in o[ENV_QD[0] : ENV_QD[1]]]
            + list(self.last_action)
        )
        self.phase = math.fmod(self.phase + frequency / CONTROL_HZ, 1.0)
        return out

    def record_action(self, action: Sequence[float]) -> None:
        if len(action) != ACTION_LEN:
            raise ValueError(f"expected {ACTION_LEN} action entries, got {len(action)}")
        self.last_action = [float(v) for v in action]


# -- weights: local file or pinned download, sha256-checked, fail closed --------------------------
def user_cache_dir() -> Path:
    """``$PG_CACHE_DIR``, else the platform's user cache directory + ``provingground``."""
    override = os.environ.get(CACHE_ENV)
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "provingground" / "cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "provingground"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "provingground"


def _check_bytes(data: bytes, sha256: str, max_bytes: int, what: str) -> bytes:
    if not 0 < len(data) <= max_bytes:
        raise WeightsError(f"{what}: size {len(data)} outside (0, {max_bytes}]")
    if data.startswith(_PICKLE_OR_ZIP):
        raise WeightsError(f"{what}: looks like a pickle or zip/TorchScript archive; refused")
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise WeightsError(f"{what}: sha256 {digest} does not match the pinned {sha256}")
    return data


def read_verified(path: str | Path, sha256: str, *, max_bytes: int = MAX_WEIGHTS_BYTES) -> bytes:
    """Read a local weights file once and return its bytes if they pass the checks."""
    p = Path(path)
    if p.suffix.lower() in _REFUSED_SUFFIXES:
        raise WeightsError(f"{p}: {p.suffix} files are never loaded (pickled code); use .onnx")
    if not p.is_file():
        raise WeightsError(f"{p}: not a regular file")
    with p.open("rb") as fh:
        data = fh.read(max_bytes + 1)
    return _check_bytes(data, sha256, max_bytes, str(p))


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """Release downloads redirect to a storage host; follow https redirects only."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise WeightsError(f"refusing a non-https redirect (HTTP {code})")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


Opener = Callable[[str, float], Any]
"""``opener(url, timeout)`` returns a readable response (a context manager); injectable in tests."""


def _default_opener(url: str, timeout: float) -> Any:
    opener = urllib.request.build_opener(_HttpsOnlyRedirect)
    req = urllib.request.Request(url, headers={"User-Agent": "provingground"})  # noqa: S310
    return opener.open(req, timeout=timeout)


def download_verified(
    url: str,
    sha256: str,
    dest: Path,
    *,
    max_bytes: int = MAX_WEIGHTS_BYTES,
    opener: Opener | None = None,
    timeout: float = DOWNLOAD_TIMEOUT_S,
) -> bytes:
    """Download ``url`` (https only), check it, then write it atomically to ``dest``."""
    if urllib.parse.urlsplit(url).scheme != "https":
        raise WeightsError("weights are only downloaded over https")
    try:
        with (opener or _default_opener)(url, timeout) as resp:
            data = resp.read(max_bytes + 1)
    except WeightsError:
        raise
    except OSError as exc:
        raise WeightsError(f"download failed: {type(exc).__name__}: {exc}") from exc
    data = _check_bytes(data, sha256, max_bytes, url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".partial-", suffix=".onnx")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except OSError as exc:
        Path(tmp).unlink(missing_ok=True)
        raise WeightsError(f"could not write the weights cache {dest}: {exc}") from exc
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return data


def resolve_weights(
    weights: str | Path | None = None,
    *,
    sha256: str | None = None,
    url: str | None = RELEASE_URL,
    cache_dir: Path | None = None,
    max_bytes: int = MAX_WEIGHTS_BYTES,
    opener: Opener | None = None,
) -> bytes:
    """The verified weight bytes, from (in order) ``weights``, ``$PG_OPEN_BIPED_REF_A_ONNX``,
    the cache, or a download from ``url``. Every source is checked against ``sha256``; a cached
    file that fails is deleted and downloaded again. ``sha256`` defaults to the pinned
    :data:`WEIGHTS_SHA256`. Raises :class:`WeightsError`."""
    sha256 = sha256 or WEIGHTS_SHA256
    local = weights if weights is not None else os.environ.get(WEIGHTS_ENV) or None
    if local is not None:
        return read_verified(local, sha256, max_bytes=max_bytes)
    cached = (cache_dir or user_cache_dir() / "reference-policies") / f"{NAME}-{sha256}.onnx"
    if cached.is_file():
        try:
            return read_verified(cached, sha256, max_bytes=max_bytes)
        except WeightsError:
            cached.unlink(missing_ok=True)  # corrupt or tampered: never used, fetched again
    if not url:
        raise WeightsError(
            f"{NAME}: the weights release is not published yet (pinned URL [TBD]). For local "
            f"testing set {WEIGHTS_ENV} (or pass --weights) to a copy whose sha256 is {sha256}"
        )
    return download_verified(url, sha256, cached, max_bytes=max_bytes, opener=opener)


# -- ONNX structural check (port of check_onnx in scripts/sandbox/biped_ref_a/sandbox_run.py) ---
def _require(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise WeightsError(
            f"{NAME} needs `{module}`; install it with: "
            "pip install 'vexlari-proving-ground[reference]'"
        ) from exc


def check_onnx_structure(
    data: bytes,
    *,
    obs_len: int = OBS_LEN,
    action_len: int = ACTION_LEN,
    max_bytes: int = MAX_WEIGHTS_BYTES,
    op_allowlist: frozenset[str] = OP_ALLOWLIST,
) -> dict[str, Any]:
    """Structural checks on ONNX bytes of unknown origin; raises :class:`WeightsError`."""
    if not 0 < len(data) <= max_bytes:
        raise WeightsError(f"ONNX size {len(data)} outside (0, {max_bytes}]")
    onnx = _require("onnx")
    try:
        model = onnx.load_from_string(data)
        onnx.checker.check_model(model)
    except Exception as exc:
        raise WeightsError(f"ONNX structural check failed: {type(exc).__name__}: {exc}") from exc
    problems: list[str] = []
    tensors = list(model.graph.initializer)
    if len(model.graph.sparse_initializer):
        problems.append("graph has sparse initializers")
    if len(model.training_info):
        problems.append("model has training_info")
    for node in model.graph.node:
        if node.domain not in ("", "ai.onnx"):
            problems.append(f"node {node.name!r} uses domain {node.domain!r}")
        if node.op_type not in op_allowlist:
            problems.append(f"op {node.op_type!r} not in the allowlist")
        for attr in node.attribute:
            if attr.g.node or attr.graphs:
                problems.append(f"node {node.name!r} has a subgraph")
            if attr.HasField("t"):
                tensors.append(attr.t)
            if attr.HasField("sparse_tensor") or len(attr.sparse_tensors):
                problems.append(f"node {node.name!r} has a sparse tensor attribute")
            tensors.extend(attr.tensors)
    for t in tensors:
        if t.data_location == onnx.TensorProto.EXTERNAL or len(t.external_data):
            problems.append(f"tensor {t.name!r} uses external data")
    for imp in model.opset_import:
        if imp.domain not in ("", "ai.onnx"):
            problems.append(f"opset import domain {imp.domain!r}")
    if model.functions:
        problems.append("model has local functions")

    def dims(values: Any) -> list[list[int]]:
        return [[d.dim_value for d in v.type.tensor_type.shape.dim] for v in values]

    graph_inputs = [i for i in model.graph.input if i.name not in {t.name for t in tensors}]
    if dims(graph_inputs) != [[1, obs_len]] or dims(model.graph.output) != [[1, action_len]]:
        problems.append(f"shapes {dims(graph_inputs)} -> {dims(model.graph.output)}")
    if problems:
        raise WeightsError("ONNX structural check failed: " + "; ".join(problems))
    return {
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "ops": sorted({n.op_type for n in model.graph.node}),
        "opset_import": {imp.domain or "ai.onnx": imp.version for imp in model.opset_import},
        "input_name": graph_inputs[0].name,
        "shapes": {"input": [1, obs_len], "output": [1, action_len]},
    }


# -- the policy -------------------------------------------------------------------------------
class OnnxReferencePolicy:
    """A real reference policy run with onnxruntime on CPU, from already verified bytes.

    The bytes must hash to ``spec.sha256`` and pass :func:`check_onnx_structure` before a
    session is created. Outputs are clipped to ``±clip``. Stateless (the observation builder
    keeps the state); one intra-op thread, so runs are repeatable on one machine.
    """

    def __init__(self, policy_spec: ReferencePolicySpec, data: bytes, *, clip: float = ACTION_CLIP):
        if policy_spec.mock:
            raise ValueError("OnnxReferencePolicy needs a spec with mock=False")
        if hashlib.sha256(data).hexdigest() != policy_spec.sha256:
            raise WeightsError("ONNX bytes do not match the spec's sha256")
        self.structure = check_onnx_structure(
            data, obs_len=policy_spec.obs_len, action_len=policy_spec.action_len
        )
        ort = _require("onnxruntime")
        self._np = _require("numpy")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self._session = ort.InferenceSession(
            data, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input = str(self.structure["input_name"])
        self._spec = policy_spec
        self.clip = float(clip)

    @property
    def spec(self) -> ReferencePolicySpec:
        return self._spec

    def reset(self, seed: int) -> None:
        """Nothing to reset: the network is feed-forward."""

    def __call__(self, observation: Sequence[float]) -> list[float]:
        np = self._np
        x = np.asarray(observation, dtype=np.float32).reshape(1, self._spec.obs_len)
        out = np.asarray(self._session.run(None, {self._input: x})[0], dtype=np.float64).ravel()
        if out.shape != (self._spec.action_len,):
            return [math.nan] * self._spec.action_len  # the agent falls back and escalates
        return [float(v) for v in np.clip(out, -self.clip, self.clip)]


def load_open_biped_ref_a(
    weights: str | Path | None = None,
    *,
    gait_frequency_hz: float = DEFAULT_GAIT_FREQUENCY_HZ,
    cache_dir: Path | None = None,
    opener: Opener | None = None,
) -> ReferencePolicyAgent:
    """The ``open-biped-ref-a`` agent: pinned weights (see :func:`resolve_weights`), the ONNX
    structural check, onnxruntime inference and the gait-clock observation builder."""
    data = resolve_weights(weights, cache_dir=cache_dir, opener=opener)
    policy = OnnxReferencePolicy(spec(), data)
    builder = GaitClockObservationBuilder(gait_frequency_hz)
    return ReferencePolicyAgent(policy, observation_builder=builder)
