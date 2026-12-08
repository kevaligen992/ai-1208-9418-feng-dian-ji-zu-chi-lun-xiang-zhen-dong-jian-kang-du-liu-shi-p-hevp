"""Data contracts for wind/RPM operating regimes and scaled vibration records."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class OperatingRegime(str, Enum):
    """Wind speed and rotor speed operating zones for onshore turbines."""

    LOW_WIND = "LOW_WIND"
    RATED_WIND = "RATED_WIND"
    HIGH_WIND = "HIGH_WIND"


class ScalerErrorCode(str, Enum):
    """Typed errors for regime band scaling."""

    UNKNOWN_REGIME = "UNKNOWN_REGIME"
    INVALID_CONFIG = "INVALID_CONFIG"
    INVALID_TRANSFORM = "INVALID_TRANSFORM"
    BASELINE_VERSION_MISMATCH = "BASELINE_VERSION_MISMATCH"


class ScalerError(ValueError):
    """Exception raised by RegimeBandScaler operations."""

    def __init__(self, code: ScalerErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class BandBoundaryConfig:
    """Boundaries partitioning nacelle telemetry into operating regimes."""

    low_wind_max_mps: float = 7.5
    rated_wind_max_mps: float = 13.5
    low_rpm_max: float = 11.5
    rated_rpm_max: float = 16.5
    min_scale_floor: float = 1e-9

    def __post_init__(self) -> None:
        if self.low_wind_max_mps <= 0.0 or self.rated_wind_max_mps <= self.low_wind_max_mps:
            raise ScalerError(
                ScalerErrorCode.INVALID_CONFIG,
                "Wind regime boundaries must satisfy 0 < low_wind_max < rated_wind_max",
            )
        if self.low_rpm_max <= 0.0 or self.rated_rpm_max <= self.low_rpm_max:
            raise ScalerError(
                ScalerErrorCode.INVALID_CONFIG,
                "RPM regime boundaries must satisfy 0 < low_rpm_max < rated_rpm_max",
            )
        if self.min_scale_floor <= 0.0:
            raise ScalerError(ScalerErrorCode.INVALID_CONFIG, "min_scale_floor must be > 0")


@dataclass(frozen=True)
class ScaledVibration:
    """Regime-normalized vibration record tied to an explicit baseline version."""

    turbine_id: str
    seq: int
    ts_ms: int
    baseline_version: int
    regime: OperatingRegime
    raw_accel_mps2: float
    normalized_z: float
    online_z: float
    baseline_center: float
    baseline_scale: float
    online_regime_mean: float
    online_regime_std: float
    regime_sample_count: int
    channel_state: str
    wind_mps: float
    rpm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "turbine_id": self.turbine_id,
            "seq": self.seq,
            "ts_ms": self.ts_ms,
            "baseline_version": self.baseline_version,
            "regime": self.regime.value,
            "raw_accel_mps2": self.raw_accel_mps2,
            "normalized_z": self.normalized_z,
            "online_z": self.online_z,
            "baseline_center": self.baseline_center,
            "baseline_scale": self.baseline_scale,
            "online_regime_mean": self.online_regime_mean,
            "online_regime_std": self.online_regime_std,
            "regime_sample_count": self.regime_sample_count,
            "channel_state": self.channel_state,
            "wind_mps": self.wind_mps,
            "rpm": self.rpm,
        }
