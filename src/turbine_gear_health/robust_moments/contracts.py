"""Data contracts for single-pass location and dispersion estimators."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class MomentQuality(str, Enum):
    """Diagnostic status of an online moment accumulator."""

    EMPTY = "EMPTY"
    SINGLE_SAMPLE = "SINGLE_SAMPLE"
    FLAT_CHANNEL = "FLAT_CHANNEL"
    HEALTHY = "HEALTHY"


class MomentErrorCode(str, Enum):
    """Error codes raised by online moment estimators."""

    NON_FINITE_VALUE = "NON_FINITE_VALUE"
    INVALID_CONFIG = "INVALID_CONFIG"
    INVALID_MERGE_STATE = "INVALID_MERGE_STATE"


class MomentError(ValueError):
    """Typed exception for invalid moment inputs or state operations."""

    def __init__(self, code: MomentErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class MomentConfig:
    """Configuration for shifted online moments and bounded quantile digest."""

    flat_epsilon: float = 1e-12
    max_centroids: int = 128
    mad_scale_factor: float = 1.4826
    sample_variance: bool = True

    def __post_init__(self) -> None:
        if self.flat_epsilon < 0.0:
            raise MomentError(MomentErrorCode.INVALID_CONFIG, "flat_epsilon must be >= 0")
        if self.max_centroids < 16:
            raise MomentError(MomentErrorCode.INVALID_CONFIG, "max_centroids must be >= 16")
        if self.mad_scale_factor <= 0.0:
            raise MomentError(MomentErrorCode.INVALID_CONFIG, "mad_scale_factor must be > 0")


@dataclass(frozen=True)
class MomentSnapshot:
    """Immutable view of online parametric and robust dispersion moments."""

    count: int
    mean: float
    variance: float
    std: float
    min_val: float | None
    max_val: float | None
    median_est: float
    mad_est: float
    iqr_est: float
    quality: MomentQuality
    shift_anchor: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "median_est": self.median_est,
            "mad_est": self.mad_est,
            "iqr_est": self.iqr_est,
            "quality": self.quality.value,
            "shift_anchor": self.shift_anchor,
        }
