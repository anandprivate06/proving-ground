"""One wording for who produced a Scorecard (ADR-0008), used by the CLI and the HTML report.

* ``SELF_ASSESSED``: produced by the open-source harness; never signed by VEXLARI.
* ``VERIFIED``: a v1 Scorecard issued by the hosted service whose signature verifies against a
  pinned VEXLARI key.
* ``UNVERIFIED_CLAIM``: a Scorecard that claims to be verified but does not verify.

Scorecard v0 has no assessment field, so it is always shown as self-assessed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from provingground.trust import Keyset, TrustError, verify_vexlari_claim

SELF_ASSESSED = "self-assessed (open-source run)"
VERIFIED = "VEXLARI-verified (hosted service)"
UNVERIFIED_CLAIM = "unverified claim (not VEXLARI-verified)"


def assessment_label(sc: Mapping[str, Any], keyset: Keyset | None = None) -> str:
    """The label to show for ``sc``. ``VERIFIED`` only if the signature checks out."""
    scoring = sc.get("scoring")
    if not isinstance(scoring, Mapping) or scoring.get("assessment") != "vexlari-verified":
        return SELF_ASSESSED
    try:
        verify_vexlari_claim(sc, keyset)
    except TrustError:
        return UNVERIFIED_CLAIM
    return VERIFIED
