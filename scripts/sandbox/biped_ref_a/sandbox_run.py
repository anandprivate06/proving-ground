"""open-biped-ref-a sandbox (ADR-0026 amendments 1 and 2). Runs ONLY inside the network-less,
read-only, non-root containers of `.github/workflows/biped-ref-a-sandbox.yml`. Two modes:

``export INPUT_DIR OUT_DIR`` (container 1, the only one that sees the third-party TorchScript
file, i.e. pickled code): exports the policy to ONNX and records the TorchScript/ONNX output
difference on seeded random inputs. Everything it writes is a **claim from untrusted code**:
the host checks the files, computes the ONNX sha256 itself and labels this findings file
untrusted.

``verify MODEL_DIR INPUT_DIR OUT_DIR`` (container 2, never sees the TorchScript file): checks
the ONNX structure (no external data, default op domain only, an op allowlist, input [1, 47]
and output [1, 12], a size cap) and re-runs the closed-loop ONNX + MuJoCo sanity check from
the ONNX alone on a mesh-free copy of the pinned MJCF (visual mesh geoms removed; collisions
are primitives only). The control loop follows the upstream sim-to-sim script (read as text,
not run): 47 observations, 12 actions, PD at every physics step, policy every `decimation`
steps. These are the findings used as evidence.

Rollouts record observed facts only (per scenario and seed): whether the fall criterion was met
and when, the minimum trunk height, the forward and lateral displacement. The scenario
settings below (duration, command, initial joint noise, fall criterion) are sanity-check
choices, not validated values [VALIDATE]; they are written into the findings.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import yaml
from defusedxml.ElementTree import fromstring as safe_fromstring
from defusedxml.ElementTree import tostring as xml_tostring

OPSET = 17
ONNX_NAME = "open-biped-ref-a.onnx"
ONNX_MAX_BYTES = 5_000_000  # size cap [VALIDATE]; the pinned TorchScript file is ~0.26 MB
OP_ALLOWLIST = frozenset({"Gemm", "MatMul", "Add", "Elu"})  # what an MLP actor exports to
N_OBS, N_ACT = 47, 12
SEEDS = (0, 1, 2, 3, 4)
DURATION_S = 10.0  # [VALIDATE] sanity-check choice
JOINT_NOISE_RAD = 0.02  # uniform initial joint-angle noise per seed [VALIDATE]
FALL_HEIGHT_FRACTION = 0.5  # fell when trunk z < this x initial trunk z [VALIDATE]
SCENARIOS: dict[str, dict[str, Any]] = {
    # command (vx, vy, yaw rate); a zero command with gait frequency 0 is upstream's "stand".
    "stand": {"command": [0.0, 0.0, 0.0]},
    # 0.5 m/s is inside the training range lin_vel_x [-1, 1]; a sanity-check choice [VALIDATE].
    "walk_forward": {"command": [0.5, 0.0, 0.0]},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quat_rotate_inverse(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_w, q_vec = q_xyzw[-1], q_xyzw[:3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = np.cross(q_vec, v) * (q_w * 2.0)
    c = q_vec * (np.dot(q_vec, v) * 2.0)
    return a - b + c


def export_onnx(policy_pt: Path, out_dir: Path, n_obs: int) -> dict[str, Any]:
    import torch  # only in the export container

    torch.manual_seed(0)
    module = torch.jit.load(str(policy_pt), map_location="cpu")
    module.eval()
    dummy = torch.zeros(1, n_obs)
    onnx_path = out_dir / ONNX_NAME
    torch.onnx.export(
        module,
        (dummy,),
        str(onnx_path),
        input_names=["obs"],
        output_names=["action"],
        opset_version=OPSET,
        dynamo=False,
    )
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    opsets = {imp.domain or "ai.onnx": imp.version for imp in model.opset_import}

    def dims(values: Any) -> list[list[int]]:
        return [[d.dim_value for d in v.type.tensor_type.shape.dim] for v in values]

    shapes = {"inputs": dims(model.graph.input), "outputs": dims(model.graph.output)}
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    max_diff = 0.0
    with torch.no_grad():
        for _ in range(64):
            x = rng.standard_normal((1, n_obs)).astype(np.float32)
            ref = module(torch.from_numpy(x)).numpy()
            got = sess.run(None, {"obs": x})[0]
            max_diff = max(max_diff, float(np.max(np.abs(ref - got))))
    return {
        "onnx_file": onnx_path.name,
        "onnx_sha256": sha256(onnx_path),
        "opset_import": opsets,
        "requested_opset": OPSET,
        "graph_shapes": shapes,
        "torchscript_vs_onnx_max_abs_diff_64_seeded_inputs": max_diff,
    }


def mesh_free_xml(src: Path) -> str:
    """Drop mesh assets and mesh geoms (all visual-only in the pinned file: contype=0)."""
    root = safe_fromstring(src.read_text())
    dropped = {"mesh_assets": 0, "mesh_geoms": 0, "collidable_mesh_geoms": 0}
    for asset in root.iter("asset"):
        for mesh in list(asset.findall("mesh")):
            asset.remove(mesh)
            dropped["mesh_assets"] += 1
    for parent in root.iter():
        for geom in list(parent.findall("geom")):
            if geom.get("type") == "mesh":
                if geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0":
                    dropped["collidable_mesh_geoms"] += 1
                parent.remove(geom)
                dropped["mesh_geoms"] += 1
    if dropped["collidable_mesh_geoms"]:
        raise SystemExit(f"refusing: the MJCF has collidable mesh geoms: {dropped}")
    print("mesh-free MJCF:", dropped, flush=True)
    return xml_tostring(root, encoding="unicode")


def build_gains(model: mujoco.MjModel, cfg: dict[str, Any]) -> tuple[np.ndarray, ...]:
    nu = model.nu
    default = np.zeros(nu, dtype=np.float32)
    kp = np.zeros(nu, dtype=np.float32)
    kd = np.zeros(nu, dtype=np.float32)
    angles = cfg["init_state"]["default_joint_angles"]
    for i in range(nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        matches = [v for k, v in angles.items() if k != "default" and k in name]
        default[i] = matches[-1] if matches else angles["default"]  # last match, as upstream
        keys = [k for k in cfg["control"]["stiffness"] if k in name]
        if not keys:
            raise SystemExit(f"no PD gain for actuator {name}")
        kp[i] = cfg["control"]["stiffness"][keys[-1]]
        kd[i] = cfg["control"]["damping"][keys[-1]]
    return default, kp, kd


def rollout(
    xml: str, cfg: dict[str, Any], sess: ort.InferenceSession, scenario: str, seed: int
) -> dict[str, Any]:
    input_name = sess.get_inputs()[0].name
    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.timestep = cfg["sim"]["dt"]
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    default, kp, kd = build_gains(model, cfg)
    rng = np.random.default_rng(seed)
    init = cfg["init_state"]
    q0 = default + rng.uniform(-JOINT_NOISE_RAD, JOINT_NOISE_RAD, size=default.shape)
    rot = init["rot"]  # x, y, z, w
    data.qpos[:] = np.concatenate([init["pos"], [rot[3], *rot[0:3]], q0])
    mujoco.mj_forward(model, data)
    norm, ctl = cfg["normalization"], cfg["control"]
    n_obs, n_act = cfg["env"]["num_observations"], cfg["env"]["num_actions"]
    command = np.asarray(SCENARIOS[scenario]["command"], dtype=np.float32)
    moving = bool(np.any(command != 0.0))
    gait_frequency = float(np.average(cfg["commands"]["gait_frequency"])) if moving else 0.0
    actions = np.zeros(n_act, dtype=np.float32)
    targets = default.copy()
    gait = 0.0
    z0, x0, y0 = float(data.qpos[2]), float(data.qpos[0]), float(data.qpos[1])
    min_z, fell_at = z0, None
    steps = round(DURATION_S / model.opt.timestep)
    for it in range(steps):
        dof_pos = data.qpos.astype(np.float32)[7:]
        dof_vel = data.qvel.astype(np.float32)[6:]
        if it % ctl["decimation"] == 0:
            quat = data.sensor("orientation").data[[1, 2, 3, 0]].astype(np.float32)
            ang_vel = data.sensor("angular-velocity").data.astype(np.float32)
            obs = np.zeros(n_obs, dtype=np.float32)
            obs[0:3] = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0])) * norm["gravity"]
            obs[3:6] = ang_vel * norm["ang_vel"]
            obs[6] = command[0] * norm["lin_vel"]
            obs[7] = command[1] * norm["lin_vel"]
            obs[8] = command[2] * norm["ang_vel"]
            obs[9] = math.cos(2 * math.pi * gait) * (gait_frequency > 1.0e-8)
            obs[10] = math.sin(2 * math.pi * gait) * (gait_frequency > 1.0e-8)
            obs[11:23] = (dof_pos - default) * norm["dof_pos"]
            obs[23:35] = dof_vel * norm["dof_vel"]
            obs[35:47] = actions
            out = sess.run(None, {input_name: obs[None, :]})[0][0]
            actions[:] = np.clip(out, -norm["clip_actions"], norm["clip_actions"])
            targets[:] = default + ctl["action_scale"] * actions
        data.ctrl[:] = np.clip(
            kp * (targets - dof_pos) - kd * dof_vel,
            model.actuator_ctrlrange[:, 0],
            model.actuator_ctrlrange[:, 1],
        )
        mujoco.mj_step(model, data)
        gait = math.fmod(gait + model.opt.timestep * gait_frequency, 1.0)
        z = float(data.qpos[2])
        min_z = min(min_z, z)
        if fell_at is None and z < FALL_HEIGHT_FRACTION * z0:
            fell_at = (it + 1) * model.opt.timestep
        if not np.all(np.isfinite(data.qpos)):
            fell_at = fell_at if fell_at is not None else (it + 1) * model.opt.timestep
            break
    return {
        "scenario": scenario,
        "seed": seed,
        "command": command.tolist(),
        "gait_frequency_hz": gait_frequency,
        "simulated_s": steps * model.opt.timestep,
        "fell": fell_at is not None,
        "time_standing_s": fell_at if fell_at is not None else steps * model.opt.timestep,
        "initial_trunk_z_m": z0,
        "min_trunk_z_m": min_z,
        "forward_displacement_x_m": float(data.qpos[0]) - x0,
        "lateral_displacement_y_m": float(data.qpos[1]) - y0,
    }


def check_onnx(path: Path) -> dict[str, Any]:
    """Structural checks on an ONNX file from untrusted code; raises SystemExit on failure."""
    size = path.stat().st_size
    if not 0 < size <= ONNX_MAX_BYTES:
        raise SystemExit(f"ONNX size {size} outside (0, {ONNX_MAX_BYTES}]")
    model = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(model)
    problems: list[str] = []
    tensors = list(model.graph.initializer)
    if len(model.graph.sparse_initializer):
        problems.append("graph has sparse initializers")
    if len(model.training_info):
        problems.append("model has training_info")
    for node in model.graph.node:
        if node.domain not in ("", "ai.onnx"):
            problems.append(f"node {node.name!r} uses domain {node.domain!r}")
        if node.op_type not in OP_ALLOWLIST:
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
    if dims(graph_inputs) != [[1, N_OBS]] or dims(model.graph.output) != [[1, N_ACT]]:
        problems.append(f"shapes {dims(graph_inputs)} -> {dims(model.graph.output)}")
    if problems:
        raise SystemExit("ONNX structural check failed: " + "; ".join(problems))
    return {
        "size_bytes": size,
        "sha256": sha256(path),
        "ops": sorted({n.op_type for n in model.graph.node}),
        "opset_import": {imp.domain or "ai.onnx": imp.version for imp in model.opset_import},
        "input_name": graph_inputs[0].name,
        "shapes": {"input": [1, N_OBS], "output": [1, N_ACT]},
    }


def versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
    }


def run_export(inputs: Path, out: Path) -> dict[str, Any]:
    import torch

    cfg = yaml.safe_load((inputs / "envs/T1.yaml").read_text())
    findings: dict[str, Any] = {
        "trust": "UNTRUSTED: written by the container that loaded the third-party TorchScript",
        "name": "open-biped-ref-a",
        "versions": {**versions(), "torch": torch.__version__},
        "export": export_onnx(inputs / "deploy/models/T1.pt", out, cfg["env"]["num_observations"]),
    }
    (out / "export-findings.untrusted.json").write_text(json.dumps(findings, indent=2) + "\n")
    return findings


def run_verify(model_dir: Path, inputs: Path, out: Path) -> dict[str, Any]:
    cfg = yaml.safe_load((inputs / "envs/T1.yaml").read_text())
    started = time.time()
    onnx_path = model_dir / ONNX_NAME
    findings: dict[str, Any] = {
        "trust": "evidence: container 2 never saw the TorchScript file; ONNX checked first",
        "name": "open-biped-ref-a",
        "versions": versions(),
        "onnx_check": check_onnx(onnx_path),
        "settings": {
            "seeds": list(SEEDS),
            "duration_s": DURATION_S,
            "joint_noise_rad": JOINT_NOISE_RAD,
            "fall_criterion": f"trunk z < {FALL_HEIGHT_FRACTION} x initial trunk z",
            "scenarios": SCENARIOS,
            "note": "sanity-check settings, not validated values [VALIDATE]",
        },
    }
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    xml = mesh_free_xml(inputs / "resources/T1/T1_locomotion.xml")
    findings["rollouts"] = [
        rollout(xml, cfg, sess, scenario, seed) for scenario in SCENARIOS for seed in SEEDS
    ]
    findings["wall_clock_s"] = round(time.time() - started, 1)
    (out / "verify-findings.json").write_text(json.dumps(findings, indent=2, sort_keys=True) + "\n")
    return findings


def main() -> int:
    mode, *args = sys.argv[1:]
    if mode == "export" and len(args) == 2:
        run_export(Path(args[0]), Path(args[1]))
    elif mode == "verify" and len(args) == 3:
        run_verify(Path(args[0]), Path(args[1]), Path(args[2]))
    else:
        raise SystemExit("usage: sandbox_run.py export IN OUT | verify MODEL IN OUT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
