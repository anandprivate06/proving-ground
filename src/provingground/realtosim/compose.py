"""Compose a customer scene with a robot into one MuJoCo world and compile it.

The built-in robot is the 3-DOF Cartesian gantry with suction gripper used by the
``mujoco-pick-place`` environment (same joints, actuators, gains and limits), mounted above the
task surface of the customer scene. Composition is text-level on the MJCF (robot elements are
prefixed ``pgrobot_``; a scene that already uses the prefix is refused). A robot from an
MJCF or URDF file is a later step (see docs/real-to-sim.md); the same text-level merge applies.

Shift ladder: scene perturbations are selected by name through
``Environment.apply_perturbation``; ``pg realtosim run --ladder`` attaches them to levels S1
(lighting, friction) and S4 (clutter placement), see pipeline.py. The mapping is a
suite-author judgement [VALIDATE].
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import os
import tempfile
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from defusedxml import ElementTree as DET

from provingground.envs.gym import _require
from provingground.realtosim.safe import BundleError, file_references, parse_xml
from provingground.realtosim.scene import SceneAsset

PREFIX = "pgrobot_"
MAX_BODIES = 5_000
MAX_GEOMS = 20_000
DETERMINISM_STEPS = 50  # engineering constant [VALIDATE]
# Gantry geometry and gains: copied from the mujoco-pick-place environment, not new numbers.
CARRIAGE_HEIGHT = 0.3
Z_RANGE = (-0.33, 0.02)
DEFAULT_SUCTION_GAIN = 6.0


@dataclass(frozen=True)
class TaskFrame:
    """Frame for observations: origin at the centre of the task surface's top face."""

    origin: tuple[float, float, float]
    object_half: float
    object_start: tuple[float, float, float]
    """Start position of the task object in world coordinates (as stated by the scene)."""


_CWD_LOCK = threading.Lock()


@contextlib.contextmanager
def empty_cwd() -> Iterator[None]:
    """Run the body with the working directory set to a fresh empty directory.

    **Not thread-safe for host applications**: the working directory is process-wide, so every
    other thread of the process sees the temporary directory while this is active (a lock only
    serialises this package's own callers). A host that embeds the library and relies on its
    cwd from other threads should run builds in a separate process."""
    with _CWD_LOCK, tempfile.TemporaryDirectory(prefix="pg-r2s-") as empty:
        previous = os.getcwd()
        os.chdir(empty)
        try:
            yield
        finally:
            os.chdir(previous)


def verify_references(mjcf: str, assets: Mapping[str, bytes]) -> None:
    """Refuse an MJCF that could make MuJoCo open anything but the given in-memory assets.

    Screens the XML with the same rules as the importers (no ``<include>``, ``<model>``,
    ``<attach>``, no ``meshdir``-style attributes, relative names only) and requires every file
    reference to be a key of ``assets``. MuJoCo falls back to the disk for a name that is
    missing from the assets, so a missing key is an error here, before MuJoCo sees it.
    """
    root = parse_xml(mjcf.encode("utf-8"))
    missing = sorted(set(file_references(root)) - set(assets))
    if missing:
        raise BundleError(f"file reference not provided as an asset: {missing[0]!r}")


def compile_model(mjcf: str, assets: Mapping[str, bytes] | None = None) -> Any:
    """Compile MJCF in memory; MuJoCo gets only ``assets`` and cannot read the disk by design.

    Layers: (1) :func:`verify_references` screens the XML and checks that every file reference
    is an in-memory asset; (2) the compile runs with the working directory set to a new empty
    directory, so a reference that slipped past (1) and MuJoCo's own disk fallback find
    nothing relative to the process's directory. Absolute paths cannot occur: they are refused
    by (1). MuJoCo's own file access is not otherwise observable from Python, so this is
    defence in depth, not proof (see docs/real-to-sim.md).
    """
    mujoco = _require("mujoco", "mujoco")
    verify_references(mjcf, assets or {})
    with empty_cwd():
        try:
            model = mujoco.MjModel.from_xml_string(mjcf, dict(assets or {}))
        except (ValueError, RuntimeError) as exc:
            raise BundleError(f"MuJoCo could not compile the scene: {str(exc)[:300]}") from exc
    if model.nbody > MAX_BODIES or model.ngeom > MAX_GEOMS:
        raise BundleError("scene is too large (bodies or geoms over the limit)")
    return model


def task_frame(scene: SceneAsset) -> TaskFrame:
    """Find the task surface and object in the compiled scene and derive the observation frame."""
    mujoco = _require("mujoco", "mujoco")
    task = scene.task
    if task is None:
        raise BundleError("the scene has no task")
    model = compile_model(scene.mjcf, dict(scene.assets))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, task["object"])
    if obj < 0:
        raise BundleError(f"task object {task['object']!r} is not a body in the scene")
    if model.body_jntnum[obj] != 1 or model.jnt_type[model.body_jntadr[obj]] != 0:
        raise BundleError("the task object must be a free body (one free joint)")
    og = int(model.body_geomadr[obj])
    if model.body_geomnum[obj] < 1 or model.geom_type[og] != mujoco.mjtGeom.mjGEOM_BOX:
        raise BundleError("the task object's first geom must be a box")
    sg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, task["surface"])
    if sg < 0:
        sb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, task["surface"])
        if sb < 0 or model.body_geomnum[sb] < 1:
            raise BundleError(f"task surface {task['surface']!r} is not a geom or body")
        sg = int(model.body_geomadr[sb])
    if model.geom_type[sg] != mujoco.mjtGeom.mjGEOM_BOX:
        raise BundleError("the task surface must be a box")
    rot = data.geom_xmat[sg].reshape(3, 3)
    half_z = float(abs(rot[2]) @ model.geom_size[sg])
    centre = data.geom_xpos[sg]
    start = data.xpos[obj]
    return TaskFrame(
        origin=(float(centre[0]), float(centre[1]), float(centre[2]) + half_z),
        object_half=float(model.geom_size[og][2]),
        object_start=(float(start[0]), float(start[1]), float(start[2])),
    )


def _n(x: float) -> str:
    return format(float(x), ".9g")


def _robot_xml(origin: tuple[float, float, float], workspace: float) -> tuple[str, str]:
    ws, (zlo, zhi) = _n(workspace), Z_RANGE
    ox, oy, oz = origin
    pad = (
        'type="box" size="0.018 0.018 0.005" pos="0 0 -0.005" mass="0.2" margin="0.004" '
        'gap="0.004" friction="1.0 0.005 0.0001" solref="0.004 1"'
    )
    body = (
        f'<body name="{PREFIX}carriage_x" pos="{_n(ox)} {_n(oy)} {_n(oz + CARRIAGE_HEIGHT)}" '
        'gravcomp="1">'
        f'<joint name="{PREFIX}x" type="slide" axis="1 0 0" limited="true" '
        f'range="-{ws} {ws}" damping="10"/>'
        '<geom type="box" size="0.02 0.02 0.01" mass="1" contype="0" conaffinity="0"/>'
        f'<body name="{PREFIX}carriage_y" gravcomp="1">'
        f'<joint name="{PREFIX}y" type="slide" axis="0 1 0" limited="true" '
        f'range="-{ws} {ws}" damping="10"/>'
        '<geom type="box" size="0.015 0.015 0.01" mass="0.5" contype="0" conaffinity="0"/>'
        f'<body name="{PREFIX}gripper" gravcomp="1">'
        f'<joint name="{PREFIX}z" type="slide" axis="0 0 1" limited="true" '
        f'range="{_n(zlo)} {_n(zhi)}" damping="10"/>'
        f'<geom name="{PREFIX}pad" {pad}/>'
        f'<site name="{PREFIX}ee" pos="0 0 -0.01"/>'
        "</body></body></body>"
    )
    act = (
        f'<position name="{PREFIX}x" joint="{PREFIX}x" kp="400" kv="40" ctrllimited="true" '
        f'ctrlrange="-{ws} {ws}" forcelimited="true" forcerange="-60 60"/>'
        f'<position name="{PREFIX}y" joint="{PREFIX}y" kp="400" kv="40" ctrllimited="true" '
        f'ctrlrange="-{ws} {ws}" forcelimited="true" forcerange="-60 60"/>'
        f'<position name="{PREFIX}z" joint="{PREFIX}z" kp="1000" kv="40" ctrllimited="true" '
        f'ctrlrange="{_n(zlo)} {_n(zhi)}" forcelimited="true" forcerange="-60 60"/>'
        f'<adhesion name="{PREFIX}suction" body="{PREFIX}gripper" ctrlrange="0 1" '
        'gain="{gain}"/>'
    )
    return body, act


def compose_mjcf(
    scene_mjcf: str, origin: tuple[float, float, float], workspace: float, suction_gain: float
) -> str:
    """Return the scene MJCF with the gantry robot merged in above ``origin``."""
    root = parse_xml(scene_mjcf.encode("utf-8"))
    if root.tag != "mujoco":
        raise BundleError("scene MJCF root must be <mujoco>")
    for el in root.iter():
        if str(el.get("name", "")).startswith(PREFIX):
            raise BundleError(f"scene uses the reserved name prefix {PREFIX!r}")
    world = root.find("worldbody")
    if world is None:
        world = parse_xml(b"<worldbody/>")
        root.append(world)
    body_xml, act_xml = _robot_xml(origin, workspace)
    wrap = parse_xml(f"<r>{body_xml}<a>{act_xml.format(gain=_n(suction_gain))}</a></r>".encode())
    body = wrap[0]
    world.append(body)
    actuator = root.find("actuator")
    if actuator is None:
        actuator = parse_xml(b"<actuator/>")
        root.append(actuator)
    actuator.extend(list(wrap[1]))
    return DET.tostring(root, encoding="unicode") + "\n"


def mujoco_version() -> str:
    return importlib.metadata.version("mujoco")


def check_determinism(mjcf: str, assets: dict[str, bytes]) -> None:
    """ADR-0017 decision 6: the physics must repeat exactly under a fixed start."""
    mujoco = _require("mujoco", "mujoco")
    finals = []
    for _ in range(2):
        model = compile_model(mjcf, assets)
        data = mujoco.MjData(model)
        for _ in range(DETERMINISM_STEPS):
            mujoco.mj_step(model, data)
        finals.append(data.qpos.copy())
    if not (finals[0] == finals[1]).all():
        raise BundleError("the scene is not deterministic: two identical runs diverged")


def verify_scene(scene: SceneAsset) -> dict[str, Any]:
    """Compile the scene (and the composed world when it has a task); return a report."""
    model = compile_model(scene.mjcf, dict(scene.assets))
    report: dict[str, Any] = {
        "compiled": True,
        "mujoco_version": mujoco_version(),
        "bodies": int(model.nbody),
        "geoms": int(model.ngeom),
        "meshes": int(model.nmesh),
    }
    check_determinism(scene.mjcf, dict(scene.assets))
    if scene.task is not None:
        frame = task_frame(scene)
        world = compose_mjcf(
            scene.mjcf, frame.origin, float(scene.task["workspace"]), DEFAULT_SUCTION_GAIN
        )
        compile_model(world, dict(scene.assets))
        check_determinism(world, dict(scene.assets))
        report["composed_with_robot"] = True
    else:
        report["composed_with_robot"] = False
    report["deterministic"] = True
    return report
