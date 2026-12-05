"""open-biped-ref-a sandbox run (ADR-0026 amendment 1). Runs ONLY inside the network-less,
read-only container of `.github/workflows/biped-ref-a-sandbox.yml`.

1. Loads the pinned TorchScript policy (third-party pickled code: this is why it is sandboxed),
   exports it to ONNX and records the opset and the largest TorchScript/ONNX output difference
   on seeded random inputs.
2. Runs a closed-loop ONNX + MuJoCo sanity check on a mesh-free copy of the pinned MJCF (the
   visual mesh geoms and mesh assets are removed; collisions are primitives only). The control
   loop follows the upstream sim-to-sim script (read as text, not run): 47 observations,
   12 actions, PD at the physics step, policy every `decimation` steps.

It records observed facts only (per scenario and seed): whether the fall criterion was met
and when, the minimum trunk height, the forward displacement. The scenario settings below
(duration, command, initial joint noise, fall criterion) are sanity-check choices, not
validated values [VALIDATE]; they are written into the findings so a run is reproducible.

Usage: sandbox_run.py INPUT_DIR OUT_DIR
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
import torch
import yaml
from defusedxml.ElementTree import fromstring as safe_fromstring
from defusedxml.ElementTree import tostring as xml_tostring

OPSET = 17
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
    torch.manual_seed(0)
    module = torch.jit.load(str(policy_pt), map_location="cpu")
    module.eval()
    dummy = torch.zeros(1, n_obs)
    onnx_path = out_dir / "open-biped-ref-a.onnx"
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
            out = sess.run(None, {"obs": obs[None, :]})[0][0]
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


def main() -> int:
    inputs, out = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = yaml.safe_load((inputs / "envs/T1.yaml").read_text())
    started = time.time()
    findings: dict[str, Any] = {
        "name": "open-biped-ref-a",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
        },
        "inputs_sha256": {
            p.relative_to(inputs).as_posix(): sha256(p)
            for p in sorted(inputs.rglob("*"))
            if p.is_file()
        },
        "settings": {
            "seeds": list(SEEDS),
            "duration_s": DURATION_S,
            "joint_noise_rad": JOINT_NOISE_RAD,
            "fall_criterion": f"trunk z < {FALL_HEIGHT_FRACTION} x initial trunk z",
            "scenarios": SCENARIOS,
            "note": "sanity-check settings, not validated values [VALIDATE]",
        },
    }
    findings["export"] = export_onnx(
        inputs / "deploy/models/T1.pt", out, cfg["env"]["num_observations"]
    )
    print("export:", json.dumps(findings["export"]), flush=True)
    sess = ort.InferenceSession(
        str(out / findings["export"]["onnx_file"]), providers=["CPUExecutionProvider"]
    )
    xml = mesh_free_xml(inputs / "resources/T1/T1_locomotion.xml")
    runs = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            result = rollout(xml, cfg, sess, scenario, seed)
            print("rollout:", json.dumps(result), flush=True)
            runs.append(result)
    findings["rollouts"] = runs
    findings["wall_clock_s"] = round(time.time() - started, 1)
    (out / "findings.json").write_text(json.dumps(findings, indent=2, sort_keys=True) + "\n")
    (out / "open-biped-ref-a.onnx.sha256").write_text(
        f"{findings['export']['onnx_sha256']}  open-biped-ref-a.onnx\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
