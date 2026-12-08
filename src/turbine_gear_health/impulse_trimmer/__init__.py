"""Public facade for bounded-memory streaming Huber/winsorized impulse suppression."""

from .contracts import (
    ImpulseKind,
    TrimmedReading,
    TrimmerConfig,
    TrimmerError,
    TrimmerErrorCode,
    TrimmerStats,
)
from .service import StreamingImpulseTrimmer

__all__ = [
    "ImpulseKind",
    "StreamingImpulseTrimmer",
    "TrimmedReading",
    "TrimmerConfig",
    "TrimmerError",
    "TrimmerErrorCode",
    "TrimmerStats",
]
