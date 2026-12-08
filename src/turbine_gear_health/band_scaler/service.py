"""Partitioned wind/RPM regime scaler preserving affine invariance and version binding."""

from __future__ import annotations

import math
from typing import Any

from turbine_gear_health.accel_feed.contracts import ChannelState, NormalizedAccelFrame
from turbine_gear_health.robust_moments.contracts import MomentSnapshot
from turbine_gear_health.robust_moments.service import OnlineMomentAccumulator
from turbine_gear_health.turbine_vault.contracts import GearboxBaseline, RegimeBaselineProfile

from .contracts import (
    BandBoundaryConfig,
    OperatingRegime,
    ScaledVibration,
    ScalerError,
    ScalerErrorCode,
)


class RegimeBandScaler:
    """Normalizes gearbox vibration per wind/RPM regime without cross-regime leakage."""

    def __init__(
        self,
        baseline: GearboxBaseline,
        boundaries: BandBoundaryConfig | None = None,
    ) -> None:
        self._boundaries = boundaries or BandBoundaryConfig()
        self._baseline = baseline
        self._accumulators: dict[OperatingRegime, OnlineMomentAccumulator] = {
            regime: OnlineMomentAccumulator() for regime in OperatingRegime
        }
        self._clipped_counts: dict[OperatingRegime, int] = {
            regime: 0 for regime in OperatingRegime
        }

    @property
    def active_baseline_version(self) -> int:
        return self._baseline.version

    @property
    def baseline(self) -> GearboxBaseline:
        return self._baseline

    def sync_baseline(self, new_baseline: GearboxBaseline) -> bool:
        """Bind to a new baseline version and reset online regime accumulators on change."""
        if new_baseline.turbine_id != self._baseline.turbine_id:
            raise ScalerError(
                ScalerErrorCode.BASELINE_VERSION_MISMATCH,
                f"Cannot bind baseline for {new_baseline.turbine_id} to scaler for {self._baseline.turbine_id}",
            )
        changed = (
            new_baseline.version != self._baseline.version
            or new_baseline.revision != self._baseline.revision
        )
        self._baseline = new_baseline
        if changed:
            self.reset_online_state()
        return changed

    def reset_online_state(self) -> None:
        """Clear all per-regime online accumulators without altering baseline profiles."""
        for acc in self._accumulators.values():
            acc.reset()
        for regime in OperatingRegime:
            self._clipped_counts[regime] = 0

    def classify_regime(self, wind_mps: float, rpm: float) -> OperatingRegime:
        """Classify operating regime using nacelle wind speed with RPM hysteresis corroboration."""
        cfg = self._boundaries
        if wind_mps < cfg.low_wind_max_mps:
            if rpm >= cfg.rated_rpm_max:
                return OperatingRegime.RATED_WIND
            return OperatingRegime.LOW_WIND
        if wind_mps < cfg.rated_wind_max_mps:
            if rpm < cfg.low_rpm_max * 0.85:
                return OperatingRegime.LOW_WIND
            return OperatingRegime.RATED_WIND
        if rpm < cfg.low_rpm_max:
            return OperatingRegime.RATED_WIND
        return OperatingRegime.HIGH_WIND

    def _profile_for(self, regime: OperatingRegime) -> RegimeBaselineProfile:
        profile = self._baseline.regimes.get(regime.value)
        if profile is not None:
            return profile
        if len(self._baseline.regimes) == 1:
            return next(iter(self._baseline.regimes.values()))
        raise ScalerError(
            ScalerErrorCode.UNKNOWN_REGIME,
            f"Baseline v{self._baseline.version} has no profile for regime {regime.value}",
        )

    def scale_frame(
        self,
        frame: NormalizedAccelFrame,
        expected_version: int | None = None,
    ) -> ScaledVibration | None:
        """Normalize a harmonized frame within its isolated operating regime."""
        if expected_version is not None and expected_version != self._baseline.version:
            raise ScalerError(
                ScalerErrorCode.BASELINE_VERSION_MISMATCH,
                f"Expected baseline v{expected_version}, active is v{self._baseline.version}",
            )

        if frame.state == ChannelState.MISSING or frame.accel_mps2 is None:
            return None
        if not math.isfinite(frame.accel_mps2):
            return None

        regime = self.classify_regime(frame.wind_mps, frame.rpm)
        profile = self._profile_for(regime)
        acc = self._accumulators[regime]

        denom = max(profile.scale_mps2, self._boundaries.min_scale_floor)
        normalized_z = (frame.accel_mps2 - profile.center_mps2) / denom

        # Compute causal online z strictly against prior observations in this regime only.
        prior_snap = acc.snapshot()
        if prior_snap.count >= 2 and prior_snap.std > self._boundaries.min_scale_floor:
            online_z = (frame.accel_mps2 - prior_snap.mean) / prior_snap.std
        else:
            online_z = normalized_z

        if frame.state == ChannelState.SENSOR_CLIPPED:
            self._clipped_counts[regime] += 1
            after_snap = prior_snap
        else:
            acc.update(frame.accel_mps2)
            after_snap = acc.snapshot()

        return ScaledVibration(
            turbine_id=frame.turbine_id,
            seq=frame.seq,
            ts_ms=frame.ts_ms,
            baseline_version=self._baseline.version,
            regime=regime,
            raw_accel_mps2=frame.accel_mps2,
            normalized_z=normalized_z,
            online_z=online_z,
            baseline_center=profile.center_mps2,
            baseline_scale=profile.scale_mps2,
            online_regime_mean=after_snap.mean,
            online_regime_std=after_snap.std,
            regime_sample_count=after_snap.count,
            channel_state=frame.state.value,
            wind_mps=frame.wind_mps,
            rpm=frame.rpm,
        )

    @staticmethod
    def affine_transform_baseline(
        baseline: GearboxBaseline,
        gain: float,
        offset: float,
    ) -> GearboxBaseline:
        """Transform baseline regime centers and scales under x' = gain * x + offset (gain > 0)."""
        if not math.isfinite(gain) or not math.isfinite(offset) or gain <= 0.0:
            raise ScalerError(
                ScalerErrorCode.INVALID_TRANSFORM,
                f"Affine transform requires finite gain > 0 and finite offset, got gain={gain}, offset={offset}",
            )
        new_regimes: dict[str, RegimeBaselineProfile] = {}
        for name, profile in baseline.regimes.items():
            new_regimes[name] = RegimeBaselineProfile(
                regime=profile.regime,
                center_mps2=gain * profile.center_mps2 + offset,
                scale_mps2=gain * profile.scale_mps2,
                reference_edges=profile.reference_edges,
                reference_hist=profile.reference_hist,
            )
        return GearboxBaseline(
            turbine_id=baseline.turbine_id,
            baseline_id=baseline.baseline_id,
            version=baseline.version,
            revision=baseline.revision,
            calibration_slope=baseline.calibration_slope,
            calibration_intercept=baseline.calibration_intercept,
            calibration_temperature=baseline.calibration_temperature,
            ood_z_threshold=baseline.ood_z_threshold,
            regimes=new_regimes,
            notes=baseline.notes,
            created_at_ms=baseline.created_at_ms,
            is_active=baseline.is_active,
        )

    def regime_statistics(self, regime: OperatingRegime) -> MomentSnapshot:
        """Return isolated online statistics for a single operating regime."""
        return self._accumulators[regime].snapshot()

    def all_regime_statistics(self) -> dict[str, dict[str, Any]]:
        """Return diagnostic snapshots for all regimes."""
        out: dict[str, dict[str, Any]] = {}
        for regime in OperatingRegime:
            snap = self._accumulators[regime].snapshot().to_dict()
            snap["clipped_count"] = self._clipped_counts[regime]
            out[regime.value] = snap
        return out
