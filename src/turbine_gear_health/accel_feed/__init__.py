"""Public facade for accelerometer stream intake and harmonization."""

from .contracts import (
    AccelUnit,
    ChannelState,
    FeedConfig,
    FeedError,
    FeedErrorCode,
    FeedMetrics,
    NormalizedAccelFrame,
    QuarantinedFrame,
    RawAccelFrame,
    normalize_unit,
)
from .service import AccelFeedProcessor

__all__ = [
    "AccelUnit",
    "ChannelState",
    "FeedConfig",
    "FeedError",
    "FeedErrorCode",
    "FeedMetrics",
    "NormalizedAccelFrame",
    "QuarantinedFrame",
    "RawAccelFrame",
    "AccelFeedProcessor",
    "normalize_unit",
]
