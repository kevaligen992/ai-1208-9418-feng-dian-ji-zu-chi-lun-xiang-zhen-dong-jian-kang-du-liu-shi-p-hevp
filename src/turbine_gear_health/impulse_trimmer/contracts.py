"""Data contracts for streaming electromagnetic impulse suppression."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ImpulseKind(str, Enum):
    """Classification of each streaming vibration sample after impulse analysis."""

    CLEAN = "CLEAN"
    TRANSIENT_EMI_SPIKE = "TRANSIENT_EMI_SPIKE"
    SUSTAINED_DEGRADATION = "SUSTAINED_DEGRADATION"
    CLIPPED_SATURATION = "CLIPPED_SATURATION"


class TrimmerErrorCode(str, Enum):
    """Typed errors for impulse trimmer configuration and inputs."""

    INVALID_CONFIG = "INVALID_CONFIG"
    NON_FINITE_INPUT = "NON_FINITE_INPUT"


class TrimmerError(ValueError):
    """Exception raised on invalid impulse trimmer inputs or configuration."""

    def __init__(self, code: TrimmerErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class TrimmerConfig:
    """Parameters governing rolling Huber location/scale and sustained wear confirmation."""

    window_size: int = 48
    huber_delta: float = 2.5
    spike_ratio_threshold: float = 3.5
    sustained_z_threshold: float = 2.2
    sustained_confirm_count: int = 4
    min_scale_floor: float = 1e-6
    huber_iterations: int = 6

    def __post_init__(self) -> None:
        if self.window_size < 6:
            raise TrimmerError(TrimmerErrorCode.INVALID_CONFIG, "window_size must be >= 6")
        if self.huber_delta <= 0.0:
            raise TrimmerError(TrimmerErrorCode.INVALID_CONFIG, "huber_delta must be > 0")
        if self.spike_ratio_threshold <= self.huber_delta * 0.5:
            raise TrimmerError(
                TrimmerErrorCode.INVALID_CONFIG,
                "spike_ratio_threshold must exceed huber_delta / 2",
            )
        if self.sustained_z_threshold <= 0.0:
            raise TrimmerError(TrimmerErrorCode.INVALID_CONFIG, "sustained_z_threshold must be > 0")
        if self.sustained_confirm_count < 2:
            raise TrimmerError(
                TrimmerErrorCode.INVALID_CONFIG,
                "sustained_confirm_count must be >= 2",
            )
        if self.min_scale_floor <= 0.0:
            raise TrimmerError(TrimmerErrorCode.INVALID_CONFIG, "min_scale_floor must be > 0")
        if self.huber_iterations < 1:
            raise TrimmerError(TrimmerErrorCode.INVALID_CONFIG, "huber_iterations must be >= 1")


@dataclass(frozen=True)
class TrimmedReading:
    """Output sample emitted by the streaming impulse trimmer."""

    turbine_id: str
    seq: int
    ts_ms: int
    raw_value: float
    trimmed_value: float
    robust_center: float
    robust_scale: float
    residual_z: float
    huber_weight: float
    kind: ImpulseKind
    consecutive_elevated: int
    is_suppressed: bool
    window_fill: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "turbine_id": self.turbine_id,
            "seq": self.seq,
            "ts_ms": self.ts_ms,
            "raw_value": self.raw_value,
            "trimmed_value": self.trimmed_value,
            "robust_center": self.robust_center,
            "robust_scale": self.robust_scale,
            "residual_z": self.residual_z,
            "huber_weight": self.huber_weight,
            "kind": self.kind.value,
            "consecutive_elevated": self.consecutive_elevated,
            "is_suppressed": self.is_suppressed,
            "window_fill": self.window_fill,
        }


@dataclass(frozen=True)
class TrimmerStats:
    """Diagnostic counters for impulse suppression and memory bounds."""

    processed_total: int
    transient_spikes_suppressed: int
    sustained_events_detected: int
    clipped_events: int
    max_observed_window_len: int
    current_consecutive_elevated: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "processed_total": self.processed_total,
            "transient_spikes_suppressed": self.transient_spikes_suppressed,
            "sustained_events_detected": self.sustained_events_detected,
            "clipped_events": self.clipped_events,
            "max_observed_window_len": self.max_observed_window_len,
            "current_consecutive_elevated": self.current_consecutive_elevated,
        }
