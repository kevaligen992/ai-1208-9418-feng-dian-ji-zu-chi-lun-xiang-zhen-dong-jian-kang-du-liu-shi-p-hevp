"""Data contracts for calibrated gearbox failure-risk probabilities and OOD alerts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class OodReason(str, Enum):
    """Reason classification for out-of-distribution vibration excursions."""

    NONE = "NONE"
    EXTREME_VIBRATION_Z = "EXTREME_VIBRATION_Z"
    SUSTAINED_RESIDUAL_EXCURSION = "SUSTAINED_RESIDUAL_EXCURSION"
    SENSOR_CLIPPED = "SENSOR_CLIPPED"


class CalibratorErrorCode(str, Enum):
    """Typed errors for probability calibration."""

    NON_FINITE_SCORE = "NON_FINITE_SCORE"
    BASELINE_VERSION_MISMATCH = "BASELINE_VERSION_MISMATCH"
    INVALID_LOGITS = "INVALID_LOGITS"


class CalibratorError(ValueError):
    """Exception raised during health risk calibration."""

    def __init__(self, code: CalibratorErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class CalibratedHealth:
    """Calibrated gearbox health score, risk probability, and OOD telemetry."""

    turbine_id: str
    seq: int
    ts_ms: int
    baseline_version: int
    regime: str
    effective_severity: float
    raw_logit: float
    failure_risk: float
    health_score: float
    tier_probabilities: dict[str, float]
    log_risk: float
    ood_flag: bool
    ood_reason: OodReason
    impulse_kind: str
    was_suppressed: bool
    wind_mps: float
    rpm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "turbine_id": self.turbine_id,
            "seq": self.seq,
            "ts_ms": self.ts_ms,
            "baseline_version": self.baseline_version,
            "regime": self.regime,
            "effective_severity": round(self.effective_severity, 6),
            "raw_logit": round(self.raw_logit, 6),
            "failure_risk": round(self.failure_risk, 6),
            "health_score": round(self.health_score, 4),
            "tier_probabilities": {k: round(v, 6) for k, v in self.tier_probabilities.items()},
            "log_risk": round(self.log_risk, 6),
            "ood_flag": self.ood_flag,
            "ood_reason": self.ood_reason.value,
            "impulse_kind": self.impulse_kind,
            "was_suppressed": self.was_suppressed,
            "wind_mps": self.wind_mps,
            "rpm": self.rpm,
        }
