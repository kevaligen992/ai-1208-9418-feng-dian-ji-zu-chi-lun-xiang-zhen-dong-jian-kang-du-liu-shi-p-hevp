"""Public facade for overflow-safe failure-risk calibration and OOD flagging."""

from .contracts import (
    CalibratedHealth,
    CalibratorError,
    CalibratorErrorCode,
    OodReason,
)
from .service import (
    HealthRiskCalibrator,
    safe_log_sigmoid,
    safe_sigmoid,
    safe_softmax,
)

__all__ = [
    "CalibratedHealth",
    "CalibratorError",
    "CalibratorErrorCode",
    "HealthRiskCalibrator",
    "OodReason",
    "safe_log_sigmoid",
    "safe_sigmoid",
    "safe_softmax",
]
