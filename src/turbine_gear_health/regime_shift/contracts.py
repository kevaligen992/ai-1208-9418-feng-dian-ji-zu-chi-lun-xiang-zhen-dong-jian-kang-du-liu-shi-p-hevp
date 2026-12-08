"""Data contracts for sliding-window vibration distribution shift alerts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ShiftLevel(str, Enum):
    """Graded severity levels for distribution drift within an operating regime."""

    NONE = "NONE"
    WATCH = "WATCH"
    ALERT = "ALERT"
    CRITICAL = "CRITICAL"


class ShiftErrorCode(str, Enum):
    """Typed errors for distribution shift computation."""

    INVALID_CONFIG = "INVALID_CONFIG"
    BASELINE_VERSION_MISMATCH = "BASELINE_VERSION_MISMATCH"
    NON_FINITE_SAMPLE = "NON_FINITE_SAMPLE"


class ShiftError(ValueError):
    """Exception raised by RegimeShiftMonitor."""

    def __init__(self, code: ShiftErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ShiftConfig:
    """Configuration for sliding-window histogram smoothing and alert thresholds."""

    window_size: int = 64
    min_samples: int = 12
    laplace_alpha: float = 0.5
    reference_epsilon: float = 1e-6
    watch_threshold: float = 0.18
    alert_threshold: float = 0.36
    critical_threshold: float = 0.56

    def __post_init__(self) -> None:
        if self.window_size < 8:
            raise ShiftError(ShiftErrorCode.INVALID_CONFIG, "window_size must be >= 8")
        if self.min_samples < 3 or self.min_samples > self.window_size:
            raise ShiftError(
                ShiftErrorCode.INVALID_CONFIG,
                "min_samples must satisfy 3 <= min_samples <= window_size",
            )
        if self.laplace_alpha <= 0.0:
            raise ShiftError(ShiftErrorCode.INVALID_CONFIG, "laplace_alpha must be > 0")
        if not (0.0 < self.watch_threshold < self.alert_threshold < self.critical_threshold):
            raise ShiftError(
                ShiftErrorCode.INVALID_CONFIG,
                "Thresholds must satisfy 0 < watch < alert < critical",
            )


@dataclass(frozen=True)
class RegimeShiftAlert:
    """Snapshot of distribution shift metrics for a single operating regime."""

    turbine_id: str
    baseline_version: int
    regime: str
    window_samples: int
    psi_score: float
    js_divergence: float
    ks_distance: float
    shift_score: float
    level: ShiftLevel
    empty_bin_count: int
    active_regime_count: int
    is_single_regime_mode: bool
    ts_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "turbine_id": self.turbine_id,
            "baseline_version": self.baseline_version,
            "regime": self.regime,
            "window_samples": self.window_samples,
            "psi_score": round(self.psi_score, 6),
            "js_divergence": round(self.js_divergence, 6),
            "ks_distance": round(self.ks_distance, 6),
            "shift_score": round(self.shift_score, 6),
            "level": self.level.value,
            "empty_bin_count": self.empty_bin_count,
            "active_regime_count": self.active_regime_count,
            "is_single_regime_mode": self.is_single_regime_mode,
            "ts_ms": self.ts_ms,
        }
