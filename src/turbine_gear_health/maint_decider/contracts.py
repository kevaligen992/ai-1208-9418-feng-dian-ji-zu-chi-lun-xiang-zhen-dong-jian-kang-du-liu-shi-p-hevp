"""Data contracts for maintenance tier decisions and stale-version quarantine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class MaintenanceTier(str, Enum):
    """Actionable gearbox maintenance escalation tiers."""

    NORMAL = "NORMAL"
    WATCH = "WATCH"
    SCHEDULE_MAINT = "SCHEDULE_MAINT"
    EMERGENCY_STOP = "EMERGENCY_STOP"


class DecisionErrorCode(str, Enum):
    """Typed errors raised by maintenance tier arbitration."""

    STALE_BASELINE_VERSION = "STALE_BASELINE_VERSION"
    INVALID_CONFIG = "INVALID_CONFIG"
    TURBINE_MISMATCH = "TURBINE_MISMATCH"


class DecisionError(ValueError):
    """Exception raised when maintenance arbitration rejects inconsistent state."""

    def __init__(self, code: DecisionErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class DeciderConfig:
    """Thresholds and hysteresis settings governing maintenance tier escalation."""

    watch_risk: float = 0.35
    schedule_risk: float = 0.62
    emergency_risk: float = 0.85
    gust_wind_delta_mps: float = 4.5
    confirm_frames: int = 3
    recovery_frames: int = 4
    max_stale_quarantine: int = 128

    def __post_init__(self) -> None:
        if not (0.0 < self.watch_risk < self.schedule_risk < self.emergency_risk < 1.0):
            raise DecisionError(
                DecisionErrorCode.INVALID_CONFIG,
                "Risk thresholds must satisfy 0 < watch < schedule < emergency < 1",
            )
        if self.gust_wind_delta_mps <= 0.0:
            raise DecisionError(
                DecisionErrorCode.INVALID_CONFIG,
                "gust_wind_delta_mps must be > 0",
            )
        if self.confirm_frames < 1 or self.recovery_frames < 1:
            raise DecisionError(
                DecisionErrorCode.INVALID_CONFIG,
                "confirm_frames and recovery_frames must be >= 1",
            )


@dataclass(frozen=True)
class StaleScoreRecord:
    """Audit entry for a health or shift evaluation rejected due to stale baseline version."""

    turbine_id: str
    seq: int
    received_version: int
    active_version: int
    source: str
    ts_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "turbine_id": self.turbine_id,
            "seq": self.seq,
            "received_version": self.received_version,
            "active_version": self.active_version,
            "source": self.source,
            "ts_ms": self.ts_ms,
        }


@dataclass(frozen=True)
class MaintenanceDecision:
    """Arbitrated gearbox maintenance directive bound to an active baseline version."""

    turbine_id: str
    seq: int
    ts_ms: int
    baseline_version: int
    tier: MaintenanceTier
    health_score: float
    failure_risk: float
    shift_level: str
    is_gust_transient: bool
    curtailment_deferred: bool
    sustained_confirm_streak: int
    reason_codes: tuple[str, ...]
    recommended_action: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "turbine_id": self.turbine_id,
            "seq": self.seq,
            "ts_ms": self.ts_ms,
            "baseline_version": self.baseline_version,
            "tier": self.tier.value,
            "health_score": round(self.health_score, 4),
            "failure_risk": round(self.failure_risk, 6),
            "shift_level": self.shift_level,
            "is_gust_transient": self.is_gust_transient,
            "curtailment_deferred": self.curtailment_deferred,
            "sustained_confirm_streak": self.sustained_confirm_streak,
            "reason_codes": list(self.reason_codes),
            "recommended_action": self.recommended_action,
        }
