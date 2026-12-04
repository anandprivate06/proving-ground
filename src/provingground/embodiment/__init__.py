"""Embodiment manifest v0 (ADR-0016): load, validate, hash, derive simulation parameters, import.

A manifest is a *declaration* of a robot's components. It never loosens an environment's hard
safety floor and is not hardware certification. See docs/embodiment.md.
"""

from __future__ import annotations

from provingground.embodiment.importers import (
    ImportRejectedError,
    import_mjcf,
    import_schematic,
    import_urdf,
)
from provingground.embodiment.manifest import (
    MAX_MANIFEST_BYTES,
    SCHEMA_VERSION,
    Embodiment,
    EmbodimentError,
    canonical_form,
    embodiment_hash,
    load_embodiment,
    load_schema,
    parse_embodiment,
    validate_manifest,
)
from provingground.embodiment.sim import (
    ActuatorLimit,
    SafetyLimits,
    SensorNoise,
    SimParams,
    apply_to_mujoco,
    derive_sim_params,
)

__all__ = [
    "MAX_MANIFEST_BYTES",
    "SCHEMA_VERSION",
    "ActuatorLimit",
    "Embodiment",
    "EmbodimentError",
    "ImportRejectedError",
    "SafetyLimits",
    "SensorNoise",
    "SimParams",
    "apply_to_mujoco",
    "canonical_form",
    "derive_sim_params",
    "embodiment_hash",
    "import_mjcf",
    "import_schematic",
    "import_urdf",
    "load_embodiment",
    "load_schema",
    "parse_embodiment",
    "validate_manifest",
]
