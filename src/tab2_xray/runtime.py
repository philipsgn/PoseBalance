"""Upload and local replay adapter. Keep the frozen NB07 inference sources intact."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core_vision.quality_gate import QualityGate, QualityGateResult

from .landmark_inference import analyze_xray
from .pii_redactor import redact_border_pii


@dataclass(frozen=True)
class _SourceQuality:
    """Pass only acquisition metrics across the redaction boundary, never raw pixels."""

    result: QualityGateResult

    def evaluate(self, image, *, domain):
        if domain != "xray_scan":
            raise ValueError("X-ray quality is only valid for the original scan")
        return self.result


def analyze_upload(
    gray: np.ndarray,
    *,
    model,
    apply_clahe=True,
    apply_pii_redaction=True,
    manual_boxes=None,
) -> tuple[dict, np.ndarray]:
    """Evaluate the source once. Only the prepared image reaches inference and preview."""
    quality = QualityGate().evaluate(gray, domain="xray_scan")
    work = gray
    pii = {
        "pii_redaction_applied": False,
        "redacted_regions_count": 0,
        "redacted_boxes": [],
    }
    if apply_pii_redaction:
        work, pii = redact_border_pii(gray, manual_boxes=manual_boxes)
        # Merging overlapping border boxes can cover the entire view.
        if quality.accepted and pii["pii_redaction_applied"] and not work.any():
            quality = QualityGate().evaluate(work, domain="xray_scan")
    result = analyze_xray(
        work,
        model=model,
        apply_clahe=apply_clahe,
        apply_pii_redaction=False,
        quality_gate=_SourceQuality(quality),
    )
    for key in ("pii_redaction_applied", "redacted_regions_count", "redacted_boxes"):
        result[key] = pii[key]
    if not quality.accepted:
        result["warning_code"] = "QUALITY_GATE_REJECTED"
    elif result["film_scope_status"] == "CHEST_INCOMPLETE":
        result["warning_code"] = "CHEST_INCOMPLETE"
    return result, work
