"""Real-to-sim (ADR-0017): capture bundle to simulation scene to scored run, offline.

Reconstruction is mocked (:class:`MockReconstructor`); MJCF and URDF scenes import through
MuJoCo; USD is a documented, unshipped hook. No module here opens a network connection or
sends telemetry. See docs/real-to-sim.md.
"""

from provingground.realtosim.bundle import CaptureBundle, validate_capture
from provingground.realtosim.importers import (
    MjcfImporter,
    MockUsdImporter,
    SceneImporter,
    UrdfImporter,
    UsdImporter,
    UsdNotInstalledError,
    import_scene_file,
)
from provingground.realtosim.pipeline import build, reconstruct
from provingground.realtosim.reconstruct import MockReconstructor, Reconstructor, SceneReconstructor
from provingground.realtosim.safe import BundleError
from provingground.realtosim.scene import SceneAsset

__all__ = [
    "BundleError",
    "CaptureBundle",
    "MjcfImporter",
    "MockReconstructor",
    "MockUsdImporter",
    "Reconstructor",
    "SceneAsset",
    "SceneImporter",
    "SceneReconstructor",
    "UrdfImporter",
    "UsdImporter",
    "UsdNotInstalledError",
    "build",
    "import_scene_file",
    "reconstruct",
    "validate_capture",
]
