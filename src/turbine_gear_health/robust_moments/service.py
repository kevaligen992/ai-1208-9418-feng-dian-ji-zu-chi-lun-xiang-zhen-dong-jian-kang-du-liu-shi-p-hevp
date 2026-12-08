"""Single-pass, shift-anchored, chunk-mergeable online moment estimation."""

from __future__ import annotations

import bisect
import math
from typing import Iterable

from .contracts import (
    MomentConfig,
    MomentError,
    MomentErrorCode,
    MomentQuality,
    MomentSnapshot,
)


class CentroidDigest:
    """Bounded-memory weighted quantile summary supporting commutative merges."""

    def __init__(self, max_centroids: int = 128) -> None:
        if max_centroids < 16:
            raise MomentError(MomentErrorCode.INVALID_CONFIG, "max_centroids must be >= 16")
        self._max_centroids = max_centroids
        self._means: list[float] = []
        self._weights: list[int] = []
        self._total_weight: int = 0

    @property
    def total_weight(self) -> int:
        return self._total_weight

    @property
    def centroid_count(self) -> int:
        return len(self._means)

    def add(self, value: float, weight: int = 1) -> None:
        """Insert a weighted observation and compress if capacity is exceeded."""
        if not math.isfinite(value):
            raise MomentError(MomentErrorCode.NON_FINITE_VALUE, f"Non-finite value: {value}")
        if weight <= 0:
            raise MomentError(MomentErrorCode.INVALID_MERGE_STATE, "weight must be positive")
        idx = bisect.bisect_left(self._means, value)
        if idx < len(self._means) and self._means[idx] == value:
            self._weights[idx] += weight
        else:
            self._means.insert(idx, value)
            self._weights.insert(idx, weight)
        self._total_weight += weight
        if len(self._means) > self._max_centroids * 2:
            self._compress()

    def _compress(self) -> None:
        if len(self._means) <= self._max_centroids:
            return
        total = self._total_weight
        if total <= 0:
            return
        target = self._max_centroids
        # Partition sorted centroids into at most `target` weight-balanced buckets.
        bucket_limit = total / float(target)
        new_means: list[float] = []
        new_weights: list[int] = []
        cur_mean = self._means[0]
        cur_weight = self._weights[0]
        for mean, weight in zip(self._means[1:], self._weights[1:]):
            at_cap = len(new_means) >= target - 1
            if at_cap or (cur_weight + weight <= bucket_limit):
                combined = cur_weight + weight
                cur_mean = cur_mean + (mean - cur_mean) * (weight / combined)
                cur_weight = combined
            else:
                new_means.append(cur_mean)
                new_weights.append(cur_weight)
                cur_mean = mean
                cur_weight = weight
        new_means.append(cur_mean)
        new_weights.append(cur_weight)
        self._means = new_means
        self._weights = new_weights

    def merge(self, other: CentroidDigest) -> CentroidDigest:
        """Return a new merged digest without mutating either input."""
        merged = CentroidDigest(max_centroids=max(self._max_centroids, other._max_centroids))
        combined_pairs = sorted(
            list(zip(self._means, self._weights)) + list(zip(other._means, other._weights)),
            key=lambda item: item[0],
        )
        for mean, weight in combined_pairs:
            if merged._means and merged._means[-1] == mean:
                merged._weights[-1] += weight
            else:
                merged._means.append(mean)
                merged._weights.append(weight)
            merged._total_weight += weight
        if len(merged._means) > merged._max_centroids:
            merged._compress()
        return merged

    def quantile(self, q: float) -> float:
        """Evaluate empirical quantile q in [0.0, 1.0]."""
        if self._total_weight == 0:
            return 0.0
        if q <= 0.0:
            return self._means[0]
        if q >= 1.0:
            return self._means[-1]
        if len(self._means) == 1:
            return self._means[0]

        target = q * self._total_weight
        cumulative = 0.0
        for idx, (mean, weight) in enumerate(zip(self._means, self._weights)):
            mid = cumulative + weight * 0.5
            if target <= mid:
                if idx == 0:
                    return mean
                prev_mean = self._means[idx - 1]
                prev_mid = cumulative - self._weights[idx - 1] * 0.5
                span = max(1e-12, mid - prev_mid)
                frac = max(0.0, min(1.0, (target - prev_mid) / span))
                return prev_mean + frac * (mean - prev_mean)
            cumulative += weight
        return self._means[-1]

    def robust_dispersion(self, mad_scale: float = 1.4826) -> tuple[float, float, float]:
        """Compute (median, scaled_mad, iqr) from the bounded centroid summary."""
        if self._total_weight == 0:
            return 0.0, 0.0, 0.0
        median = self.quantile(0.5)
        q25 = self.quantile(0.25)
        q75 = self.quantile(0.75)
        iqr = max(0.0, q75 - q25)
        abs_dev_digest = CentroidDigest(max_centroids=self._max_centroids)
        for mean, weight in zip(self._means, self._weights):
            abs_dev_digest.add(abs(mean - median), weight=weight)
        raw_mad = abs_dev_digest.quantile(0.5)
        return median, raw_mad * mad_scale, iqr

    def copy(self) -> CentroidDigest:
        clone = CentroidDigest(max_centroids=self._max_centroids)
        clone._means = list(self._means)
        clone._weights = list(self._weights)
        clone._total_weight = self._total_weight
        return clone


class OnlineMomentAccumulator:
    """Shift-anchored online mean/variance accumulator with exact chunk merging."""

    def __init__(self, config: MomentConfig | None = None) -> None:
        self._config = config or MomentConfig()
        self._count: int = 0
        self._anchor: float = 0.0
        self._shifted_mean: float = 0.0
        self._m2: float = 0.0
        self._min_val: float | None = None
        self._max_val: float | None = None
        self._digest = CentroidDigest(max_centroids=self._config.max_centroids)

    @property
    def count(self) -> int:
        return self._count

    def reset(self) -> None:
        self._count = 0
        self._anchor = 0.0
        self._shifted_mean = 0.0
        self._m2 = 0.0
        self._min_val = None
        self._max_val = None
        self._digest = CentroidDigest(max_centroids=self._config.max_centroids)

    def update(self, value: float) -> None:
        """Fold one finite reading into shifted moments and robust digest."""
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise MomentError(
                MomentErrorCode.NON_FINITE_VALUE,
                f"Expected finite numeric value, got {value!r}",
            )
        val = float(value)
        if self._count == 0:
            self._anchor = val
            self._count = 1
            self._shifted_mean = 0.0
            self._m2 = 0.0
            self._min_val = val
            self._max_val = val
        else:
            shifted = val - self._anchor
            self._count += 1
            delta = shifted - self._shifted_mean
            self._shifted_mean += delta / self._count
            delta2 = shifted - self._shifted_mean
            self._m2 = max(0.0, self._m2 + delta * delta2)
            if self._min_val is None or val < self._min_val:
                self._min_val = val
            if self._max_val is None or val > self._max_val:
                self._max_val = val
        self._digest.add(val)

    def update_many(self, values: Iterable[float]) -> None:
        """Fold an iterable of finite readings into the accumulator."""
        for value in values:
            self.update(value)

    def merge(self, other: OnlineMomentAccumulator) -> OnlineMomentAccumulator:
        """Merge two accumulators while preserving anchor precision and commutativity."""
        if not isinstance(other, OnlineMomentAccumulator):
            raise MomentError(
                MomentErrorCode.INVALID_MERGE_STATE,
                "Can only merge another OnlineMomentAccumulator",
            )
        merged = OnlineMomentAccumulator(config=self._config)
        if self._count == 0 and other._count == 0:
            return merged
        if self._count == 0:
            return other.copy()
        if other._count == 0:
            return self.copy()

        # Re-express both accumulators relative to a shared deterministic anchor.
        shared_anchor = min(self._anchor, other._anchor)
        mean_a = self._shifted_mean + (self._anchor - shared_anchor)
        mean_b = other._shifted_mean + (other._anchor - shared_anchor)
        n_a = self._count
        n_b = other._count
        total = n_a + n_b
        delta = mean_b - mean_a

        merged._anchor = shared_anchor
        merged._count = total
        merged._shifted_mean = (n_a * mean_a + n_b * mean_b) / total
        merged._m2 = max(0.0, self._m2 + other._m2 + (delta * delta) * (n_a * n_b / total))
        merged._min_val = min(self._min_val, other._min_val)  # type: ignore[type-var]
        merged._max_val = max(self._max_val, other._max_val)  # type: ignore[type-var]
        merged._digest = self._digest.merge(other._digest)
        return merged

    def copy(self) -> OnlineMomentAccumulator:
        clone = OnlineMomentAccumulator(config=self._config)
        clone._count = self._count
        clone._anchor = self._anchor
        clone._shifted_mean = self._shifted_mean
        clone._m2 = self._m2
        clone._min_val = self._min_val
        clone._max_val = self._max_val
        clone._digest = self._digest.copy()
        return clone

    def _compute_variance(self) -> float:
        if self._count <= 1:
            return 0.0
        denom = (self._count - 1) if self._config.sample_variance else self._count
        var = max(0.0, self._m2 / denom)
        return 0.0 if var <= self._config.flat_epsilon else var

    def snapshot(self) -> MomentSnapshot:
        """Produce an immutable snapshot of current online statistics."""
        if self._count == 0:
            return MomentSnapshot(
                count=0,
                mean=0.0,
                variance=0.0,
                std=0.0,
                min_val=None,
                max_val=None,
                median_est=0.0,
                mad_est=0.0,
                iqr_est=0.0,
                quality=MomentQuality.EMPTY,
                shift_anchor=0.0,
            )
        mean = self._anchor + self._shifted_mean
        variance = self._compute_variance()
        std = math.sqrt(variance) if variance > 0.0 else 0.0
        median, mad, iqr = self._digest.robust_dispersion(self._config.mad_scale_factor)
        if self._count == 1:
            quality = MomentQuality.SINGLE_SAMPLE
        elif variance <= self._config.flat_epsilon and mad <= self._config.flat_epsilon:
            quality = MomentQuality.FLAT_CHANNEL
        else:
            quality = MomentQuality.HEALTHY
        return MomentSnapshot(
            count=self._count,
            mean=mean,
            variance=variance,
            std=std,
            min_val=self._min_val,
            max_val=self._max_val,
            median_est=median,
            mad_est=mad,
            iqr_est=iqr,
            quality=quality,
            shift_anchor=self._anchor,
        )

    def z_score(self, value: float) -> float:
        """Compute parametric standardized deviation safely on flat or sparse channels."""
        if not math.isfinite(value):
            raise MomentError(MomentErrorCode.NON_FINITE_VALUE, f"Non-finite value: {value}")
        snap = self.snapshot()
        if snap.count <= 1 or snap.std <= self._config.flat_epsilon:
            return 0.0
        return (value - snap.mean) / snap.std

    def robust_z_score(self, value: float) -> float:
        """Compute robust standardized deviation with safe fallback when MAD collapses."""
        if not math.isfinite(value):
            raise MomentError(MomentErrorCode.NON_FINITE_VALUE, f"Non-finite value: {value}")
        snap = self.snapshot()
        if snap.count <= 1:
            return 0.0
        scale = snap.mad_est
        if scale <= self._config.flat_epsilon:
            scale = snap.iqr_est / 1.349 if snap.iqr_est > self._config.flat_epsilon else snap.std
        if scale <= self._config.flat_epsilon:
            return 0.0
        return (value - snap.median_est) / scale
