"""The ``Reconstructor`` interface and the ``MockReconstructor`` (ADR-0017 decision 4).

A reconstructor turns a :class:`CaptureBundle` (photos, video, depth, point cloud or mesh,
plus metadata) into a :class:`SceneAsset`. **No real reconstruction tool is integrated**:
the licences of the candidates (3D Gaussian Splatting reference code, nerfstudio) are
**[verify]** in ADR-0017, and none has been verified for our use. The only implementation is
:class:`MockReconstructor`, which ignores the media and builds a scene from the structured
manifest in the bundle (room dimensions, objects with poses and sizes, materials and
friction, all stated by the capturer and **[VALIDATE]**). It is deterministic: the same
manifest gives byte-identical MJCF and the same scene hash.

A real backend must subclass :class:`Reconstructor`, record its licence in ``licence`` and in
THIRD_PARTY_NOTICES.md, and run offline (no network, no telemetry).
"""

from __future__ import annotations

import importlib.metadata
from abc import ABC, abstractmethod
from typing import Any

from provingground.realtosim.bundle import CaptureBundle
from provingground.realtosim.safe import BundleError
from provingground.realtosim.scene import SceneAsset

try:
    _VERSION = importlib.metadata.version("vexlari-proving-ground")
except importlib.metadata.PackageNotFoundError:  # pragma: no cover - source checkout
    _VERSION = "0+unknown"


class Reconstructor(ABC):
    """Capture bundle in, scene out. Must be offline and must not copy raw media."""

    name: str
    version: str
    licence: str
    """SPDX id or ``[verify]``; recorded in the scene provenance."""

    @abstractmethod
    def reconstruct(self, bundle: CaptureBundle) -> SceneAsset: ...


SceneReconstructor = Reconstructor  # the name used in ADR-0017


def _n(x: float) -> str:
    return format(float(x), ".9g")


def _vec(values: Any) -> str:
    return " ".join(_n(v) for v in values)


class MockReconstructor(Reconstructor):
    """Builds a scene from the structured manifest. Mocked, not a reconstruction."""

    name = "mock-structured"
    version = "0.1.0"
    licence = "Apache-2.0"

    def reconstruct(self, bundle: CaptureBundle) -> SceneAsset:
        src = bundle.scene_source
        if src["kind"] != "structured":
            raise BundleError(
                "MockReconstructor builds only from a structured scene source; "
                "use import_scene_file for MJCF, URDF or USD files"
            )
        scene = bundle.document["scene"]
        mjcf, assets, defaulted = _structured_mjcf(bundle, src)
        provenance = {
            "tool": self.name,
            "tool_version": self.version,
            "harness_version": _VERSION,
            "licence": self.licence,
            "label": "imported scene: built from a structured manifest by a mock "
            "reconstructor; media inputs were hashed, not used",
            "media_used": False,
            **bundle.provenance_summary(),
        }
        return SceneAsset(
            name=bundle.name,
            mjcf=mjcf,
            assets=assets,
            description={
                "source": src,
                "task": scene.get("task"),
                "perturbations": list(scene.get("perturbations", ())),
            },
            provenance=provenance,
            defaulted=tuple(defaulted),
        )


def _geom(o: dict[str, Any], mats: dict[str, Any], name: str, pos: str) -> str:
    m = mats[o["material"]]
    s = o["size"]
    attrs = (
        f'name="{name}" pos="{pos}" euler="0 0 {_n(o.get("yaw_deg", 0.0))}" '
        f'friction="{_vec(m["friction"])}" rgba="{_vec(m["rgba"])}"'
    )
    if "mass" in o:
        attrs += f' mass="{_n(o["mass"])}"'
    shape = o["shape"]
    if shape == "box":
        return f'<geom type="box" size="{_vec([v / 2 for v in s])}" {attrs}/>'
    if shape == "cylinder":
        return f'<geom type="cylinder" size="{_n(s[0])} {_n(s[1] / 2)}" {attrs}/>'
    if shape == "sphere":
        return f'<geom type="sphere" size="{_n(s[0])}" {attrs}/>'
    return f'<geom type="mesh" mesh="mesh_{o["id"]}" {attrs}/>'


def _structured_mjcf(
    bundle: CaptureBundle, src: dict[str, Any]
) -> tuple[str, dict[str, bytes], list[str]]:
    room, mats = src["room"], src["materials"]
    w, d, h = room["size"]
    t = room["wall_thickness"]
    defaulted: list[str] = []
    assets: dict[str, bytes] = {}
    asset_xml: list[str] = []
    body: list[str] = []
    fm, wm = mats[room["floor_material"]], mats[room["wall_material"]]

    def fixed(name: str, pos: list[float], size: list[float], m: dict[str, Any]) -> str:
        return (
            f'<geom name="{name}" type="box" pos="{_vec(pos)}" size="{_vec(size)}" '
            f'friction="{_vec(m["friction"])}" rgba="{_vec(m["rgba"])}"/>'
        )

    body.append(fixed("floor", [0, 0, -t / 2], [w / 2 + t, d / 2 + t, t / 2], fm))
    body += [
        fixed("wall_n", [0, d / 2 + t / 2, h / 2], [w / 2 + t, t / 2, h / 2], wm),
        fixed("wall_s", [0, -d / 2 - t / 2, h / 2], [w / 2 + t, t / 2, h / 2], wm),
        fixed("wall_e", [w / 2 + t / 2, 0, h / 2], [t / 2, d / 2, h / 2], wm),
        fixed("wall_w", [-w / 2 - t / 2, 0, h / 2], [t / 2, d / 2, h / 2], wm),
    ]
    for o in src["objects"]:
        base = float(o.get("base_z", 0.0))
        s = o["size"]
        if o["shape"] == "box":
            z = base + s[2] / 2
        elif o["shape"] == "cylinder":
            z = base + s[1] / 2
        elif o["shape"] == "sphere":
            z = base + s[0]
        else:
            z = base
            inp = bundle.inputs[o["mesh_input"]]
            assets[inp.path] = bundle.read_asset(inp.path)
            asset_xml.append(
                f'<mesh name="mesh_{o["id"]}" file="{inp.path}" scale="{_vec([s[0]] * 3)}"/>'
            )
        pos = _vec([*o["position"], z])
        if o.get("movable", False):
            if "mass" not in o:
                defaulted.append(f"{o['id']}: mass not stated; MuJoCo default density used")
            body.append(
                f'<body name="{o["id"]}" pos="{_vec([*o["position"], z])}">'
                f'<freejoint name="{o["id"]}"/>{_geom(o, mats, o["id"], "0 0 0")}</body>'
            )
        else:
            body.append(_geom(o, mats, o["id"], pos))
    assets_block = f"<asset>{''.join(asset_xml)}</asset>" if asset_xml else ""
    mjcf = (
        f'<mujoco model="pg-scene-{bundle.name}">\n'
        '  <option timestep="0.002" gravity="0 0 -9.81"/>\n'
        '  <default><geom solref="0.004 1"/></default>\n'
        f"  {assets_block}\n"
        "  <worldbody>\n"
        f'    <light name="pg_light" pos="0 0 {_n(h)}" dir="0 0 -1"/>\n'
        + "".join(f"    {line}\n" for line in body)
        + "  </worldbody>\n</mujoco>\n"
    )
    return mjcf, assets, defaulted
