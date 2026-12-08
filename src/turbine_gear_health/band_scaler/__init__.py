"""Public facade for operating-regime band classification and affine-invariant scaling."""

from .contracts import (
    BandBoundaryConfig,
    OperatingRegime,
    ScaledVibration,
    ScalerError,
    ScalerErrorCode,
)
from .service import RegimeBandScaler

__all__ = [
    "BandBoundaryConfig",
    "OperatingRegime",
    "RegimeBandScaler",
    "ScaledVibration",
    "ScalerError",
    "ScalerErrorCode",
]
