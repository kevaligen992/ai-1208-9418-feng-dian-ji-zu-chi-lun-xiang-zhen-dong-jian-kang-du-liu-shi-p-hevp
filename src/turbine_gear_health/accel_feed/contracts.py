"""Data contracts for raw and harmonized accelerometer telemetry frames."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AccelUnit(str, Enum):
    """Supported physical units for gearbox accelerometer streams."""

    G = "g"
    MPS2 = "m/s^2"


class ChannelState(str, Enum):
    """Tri-state plus nominal status classification for telemetry channels."""

    OK = "OK"
    MISSING = "MISSING"
    ZERO_READING = "ZERO_READING"
    SENSOR_CLIPPED = "SENSOR_CLIPPED"


class FeedErrorCode(str, Enum):
    """Structured error codes for stream intake validation and ordering."""

    INVALID_FRAME = "INVALID_FRAME"
    UNSUPPORTED_UNIT = "UNSUPPORTED_UNIT"
    INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
    LATE_FRAME_DROPPED = "LATE_FRAME_DROPPED"
    BUFFER_OVERFLOW = "BUFFER_OVERFLOW"


class FeedError(ValueError):
    """Raised when an incoming telemetry frame violates intake contracts."""

    def __init__(self, code: FeedErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def normalize_unit(raw_unit: str) -> AccelUnit:
    """Resolve unit strings into canonical AccelUnit values."""
    if not isinstance(raw_unit, str):
        raise FeedError(FeedErrorCode.UNSUPPORTED_UNIT, "Unit must be a string")
    cleaned = raw_unit.strip().lower().replace(" ", "")
    if cleaned in {"g", "gn", "gravity"}:
        return AccelUnit.G
    if cleaned in {"m/s^2", "m/s2", "mps2", "m_s2", "m/s**2"}:
        return AccelUnit.MPS2
    raise FeedError(
        FeedErrorCode.UNSUPPORTED_UNIT,
        f"Unsupported acceleration unit: {raw_unit!r}",
    )


@dataclass(frozen=True)
class FeedConfig:
    """Configuration governing unit conversion and bounded reorder buffering."""

    gravity_mps2: float = 9.80665
    max_buffer_frames: int = 512
    watermark_delay_ms: int = 1500
    clip_limit_mps2: float = 180.0
    zero_epsilon: float = 1e-12
    max_quarantine_records: int = 256

    def __post_init__(self) -> None:
        if self.gravity_mps2 <= 0.0:
            raise FeedError(FeedErrorCode.INVALID_FRAME, "gravity_mps2 must be positive")
        if self.max_buffer_frames < 2:
            raise FeedError(FeedErrorCode.INVALID_FRAME, "max_buffer_frames must be >= 2")
        if self.watermark_delay_ms < 0:
            raise FeedError(FeedErrorCode.INVALID_FRAME, "watermark_delay_ms must be >= 0")
        if self.clip_limit_mps2 <= 0.0:
            raise FeedError(FeedErrorCode.INVALID_FRAME, "clip_limit_mps2 must be positive")


@dataclass(frozen=True)
class RawAccelFrame:
    """Unprocessed SCADA telemetry frame arriving from a nacelle sensor gateway."""

    turbine_id: str
    seq: int
    ts_ms: int
    value: float | None
    unit: str
    wind_mps: float
    rpm: float
    status: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any], default_turbine_id: str = "") -> RawAccelFrame:
        """Construct and loosely validate a RawAccelFrame from a JSON-like mapping."""
        if not isinstance(payload, dict):
            raise FeedError(FeedErrorCode.INVALID_FRAME, "Frame payload must be an object")
        turbine_id = str(payload.get("turbine_id") or default_turbine_id).strip()
        if not turbine_id:
            raise FeedError(FeedErrorCode.INVALID_FRAME, "Missing turbine_id")
        try:
            seq = int(payload["seq"])
            ts_ms = int(payload["ts_ms"])
            wind_mps = float(payload["wind_mps"])
            rpm = float(payload["rpm"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FeedError(FeedErrorCode.INVALID_FRAME, f"Invalid frame fields: {exc}") from exc
        raw_val = payload.get("value")
        value: float | None
        if raw_val is None:
            value = None
        else:
            try:
                value = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise FeedError(FeedErrorCode.INVALID_FRAME, f"Invalid numeric value: {exc}") from exc
        unit = str(payload.get("unit", "m/s^2"))
        status_raw = payload.get("status")
        status = None if status_raw is None else str(status_raw).strip().upper()
        return cls(
            turbine_id=turbine_id,
            seq=seq,
            ts_ms=ts_ms,
            value=value,
            unit=unit,
            wind_mps=wind_mps,
            rpm=rpm,
            status=status,
        )


@dataclass(frozen=True)
class NormalizedAccelFrame:
    """Canonical m/s^2 vibration frame with explicit channel state metadata."""

    turbine_id: str
    seq: int
    ts_ms: int
    accel_mps2: float | None
    original_unit: AccelUnit
    wind_mps: float
    rpm: float
    state: ChannelState
    is_late: bool = False
    was_reordered: bool = False

    def is_usable_for_moments(self) -> bool:
        """Return True if frame value belongs to valid physical vibration statistics."""
        return (
            self.state in (ChannelState.OK, ChannelState.ZERO_READING)
            and self.accel_mps2 is not None
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "turbine_id": self.turbine_id,
            "seq": self.seq,
            "ts_ms": self.ts_ms,
            "accel_mps2": self.accel_mps2,
            "original_unit": self.original_unit.value,
            "wind_mps": self.wind_mps,
            "rpm": self.rpm,
            "state": self.state.value,
            "is_late": self.is_late,
            "was_reordered": self.was_reordered,
        }


@dataclass(frozen=True)
class QuarantinedFrame:
    """Record of a frame rejected due to excessive lateness or buffer overflow."""

    turbine_id: str
    seq: int
    ts_ms: int
    code: FeedErrorCode
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "turbine_id": self.turbine_id,
            "seq": self.seq,
            "ts_ms": self.ts_ms,
            "code": self.code.value,
            "reason": self.reason,
        }


@dataclass
class FeedMetrics:
    """Operational counters tracking telemetry quality and ordering behavior."""

    ingested_total: int = 0
    emitted_total: int = 0
    ok_count: int = 0
    missing_count: int = 0
    zero_reading_count: int = 0
    clipped_count: int = 0
    late_reordered_count: int = 0
    dropped_late_count: int = 0
    evicted_overflow_count: int = 0
    duplicate_seq_count: int = 0
    watermark_ms: int = 0
    buffered_count: int = 0
    last_emitted_ts_ms: int = 0
    extra_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ingested_total": self.ingested_total,
            "emitted_total": self.emitted_total,
            "ok_count": self.ok_count,
            "missing_count": self.missing_count,
            "zero_reading_count": self.zero_reading_count,
            "clipped_count": self.clipped_count,
            "late_reordered_count": self.late_reordered_count,
            "dropped_late_count": self.dropped_late_count,
            "evicted_overflow_count": self.evicted_overflow_count,
            "duplicate_seq_count": self.duplicate_seq_count,
            "watermark_ms": self.watermark_ms,
            "buffered_count": self.buffered_count,
            "last_emitted_ts_ms": self.last_emitted_ts_ms,
        }
