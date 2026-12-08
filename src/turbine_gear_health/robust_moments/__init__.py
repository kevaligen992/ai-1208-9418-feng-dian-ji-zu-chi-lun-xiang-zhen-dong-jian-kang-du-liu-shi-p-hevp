"""Public facade for numerically stable online moments and robust dispersion."""

from .contracts import (
    MomentConfig,
    MomentError,
    MomentErrorCode,
    MomentQuality,
    MomentSnapshot,
)
from .service import CentroidDigest, OnlineMomentAccumulator

__all__ = [
    "CentroidDigest",
    "MomentConfig",
    "MomentError",
    "MomentErrorCode",
    "MomentQuality",
    "MomentSnapshot",
    "OnlineMomentAccumulator",
]
