"""Sliding-window distribution shift monitor resilient to empty bins and single-regime streams."""

from __future__ import annotations

import bisect
from collections import deque
import math
from typing import Sequence

from turbine_gear_health.band_scaler.contracts import OperatingRegime, ScaledVibration
from turbine_gear_health.turbine_vault.contracts import GearboxBaseline, RegimeBaselineProfile

from .contracts import (
    RegimeShiftAlert,
    ShiftConfig,
    ShiftError,
    ShiftErrorCode,
    ShiftLevel,
)


class RegimeShiftMonitor:
    """Monitors per-regime vibration distribution drift relative to the active baseline."""

    def __init__(
        self,
        baseline: GearboxBaseline,
        config: ShiftConfig | None = None,
    ) -> None:
        self._config = config or ShiftConfig()
        self._baseline = baseline
        self._windows: dict[str, deque[float]] = {
            regime.value: deque(maxlen=self._config.window_size) for regime in OperatingRegime
        }
        self._last_ts: dict[str, int] = {regime.value: 0 for regime in OperatingRegime}
        self._latest_alerts: dict[str, RegimeShiftAlert] = {}

    @property
    def active_baseline_version(self) -> int:
        return self._baseline.version

    @property
    def config(self) -> ShiftConfig:
        return self._config

    def sync_baseline(self, new_baseline: GearboxBaseline) -> bool:
        """Bind to a new baseline version and clear sliding windows on version change."""
        if new_baseline.turbine_id != self._baseline.turbine_id:
            raise ShiftError(
                ShiftErrorCode.BASELINE_VERSION_MISMATCH,
                f"Baseline turbine {new_baseline.turbine_id} mismatches {self._baseline.turbine_id}",
            )
        changed = (
            new_baseline.version != self._baseline.version
            or new_baseline.revision != self._baseline.revision
        )
        self._baseline = new_baseline
        if changed:
            self.reset()
        return changed

    def reset(self) -> None:
        for window in self._windows.values():
            window.clear()
        for key in self._last_ts:
            self._last_ts[key] = 0
        self._latest_alerts.clear()

    def _profile_for(self, regime_name: str) -> RegimeBaselineProfile:
        profile = self._baseline.regimes.get(regime_name)
        if profile is not None:
            return profile
        return next(iter(self._baseline.regimes.values()))

    @staticmethod
    def _bin_values(values: Sequence[float], edges: Sequence[float]) -> list[int]:
        counts = [0 for _ in range(len(edges) + 1)]
        for v in values:
            idx = bisect.bisect_right(edges, v)
            counts[idx] += 1
        return counts

    def _smoothed_probabilities(
        self, counts: Sequence[int], ref_hist: Sequence[float]
    ) -> tuple[list[float], list[float], int]:
        """Compute strictly positive live and reference bin distributions."""
        num_bins = len(counts)
        empty_bins = sum(1 for c in counts if c == 0)
        total = float(sum(counts))
        alpha = self._config.laplace_alpha
        live_denom = total + num_bins * alpha
        live_probs = [(c + alpha) / live_denom for c in counts]

        eps = self._config.reference_epsilon
        raw_ref = [max(0.0, float(v)) + eps for v in ref_hist]
        ref_sum = sum(raw_ref)
        ref_probs = [v / ref_sum for v in raw_ref]
        return live_probs, ref_probs, empty_bins

    @staticmethod
    def _divergence_metrics(
        live_probs: Sequence[float], ref_probs: Sequence[float]
    ) -> tuple[float, float, float]:
        """Compute finite (PSI, normalized JS divergence, discrete KS distance)."""
        psi = 0.0
        js_raw = 0.0
        cdf_live = 0.0
        cdf_ref = 0.0
        ks_dist = 0.0
        for p, q in zip(live_probs, ref_probs):
            psi += (p - q) * math.log(p / q)
            m = 0.5 * (p + q)
            js_raw += 0.5 * p * math.log(p / m) + 0.5 * q * math.log(q / m)
            cdf_live += p
            cdf_ref += q
            ks_dist = max(ks_dist, abs(cdf_live - cdf_ref))
        js_norm = max(0.0, min(1.0, js_raw / math.log(2.0)))
        return max(0.0, psi), js_norm, max(0.0, min(1.0, ks_dist))

    def _grade_level(self, shift_score: float) -> ShiftLevel:
        cfg = self._config
        if shift_score >= cfg.critical_threshold:
            return ShiftLevel.CRITICAL
        if shift_score >= cfg.alert_threshold:
            return ShiftLevel.ALERT
        if shift_score >= cfg.watch_threshold:
            return ShiftLevel.WATCH
        return ShiftLevel.NONE

    def _active_regime_count(self) -> int:
        return sum(1 for w in self._windows.values() if len(w) > 0)

    def observe(
        self,
        scaled: ScaledVibration,
        trimmed_z: float | None = None,
    ) -> RegimeShiftAlert:
        """Append one regime-scaled reading to its sliding window and evaluate drift."""
        if scaled.baseline_version != self._baseline.version:
            raise ShiftError(
                ShiftErrorCode.BASELINE_VERSION_MISMATCH,
                f"Scaled vibration version v{scaled.baseline_version} != active v{self._baseline.version}",
            )
        sample_z = scaled.normalized_z if trimmed_z is None else trimmed_z
        if not isinstance(sample_z, (int, float)) or not math.isfinite(sample_z):
            raise ShiftError(
                ShiftErrorCode.NON_FINITE_SAMPLE,
                f"Shift monitor requires finite sample, got {sample_z!r}",
            )

        regime_name = scaled.regime.value
        if regime_name not in self._windows:
            self._windows[regime_name] = deque(maxlen=self._config.window_size)
            self._last_ts[regime_name] = 0
        self._windows[regime_name].append(float(sample_z))
        self._last_ts[regime_name] = scaled.ts_ms
        alert = self.evaluate_regime(regime_name)
        self._latest_alerts[regime_name] = alert
        return alert

    def evaluate_regime(self, regime_name: str) -> RegimeShiftAlert:
        """Evaluate current distribution shift for one regime without mutating windows."""
        window = self._windows.get(regime_name)
        samples = list(window) if window is not None else []
        active_count = self._active_regime_count()
        single_regime = active_count <= 1
        ts_ms = self._last_ts.get(regime_name, 0)

        if len(samples) < self._config.min_samples:
            return RegimeShiftAlert(
                turbine_id=self._baseline.turbine_id,
                baseline_version=self._baseline.version,
                regime=regime_name,
                window_samples=len(samples),
                psi_score=0.0,
                js_divergence=0.0,
                ks_distance=0.0,
                shift_score=0.0,
                level=ShiftLevel.NONE,
                empty_bin_count=0,
                active_regime_count=active_count,
                is_single_regime_mode=single_regime,
                ts_ms=ts_ms,
            )

        profile = self._profile_for(regime_name)
        counts = self._bin_values(samples, profile.reference_edges)
        live_probs, ref_probs, empty_bins = self._smoothed_probabilities(
            counts, profile.reference_hist
        )
        psi, js_norm, ks_dist = self._divergence_metrics(live_probs, ref_probs)
        psi_norm = min(1.0, psi / 1.5)
        shift_score = 0.50 * js_norm + 0.30 * ks_dist + 0.20 * psi_norm
        level = self._grade_level(shift_score)

        return RegimeShiftAlert(
            turbine_id=self._baseline.turbine_id,
            baseline_version=self._baseline.version,
            regime=regime_name,
            window_samples=len(samples),
            psi_score=psi,
            js_divergence=js_norm,
            ks_distance=ks_dist,
            shift_score=shift_score,
            level=level,
            empty_bin_count=empty_bins,
            active_regime_count=active_count,
            is_single_regime_mode=single_regime,
            ts_ms=ts_ms,
        )

    def current_alerts(self) -> list[RegimeShiftAlert]:
        """Return evaluated shift status across all tracked operating regimes."""
        alerts: list[RegimeShiftAlert] = []
        for regime_name in sorted(self._windows.keys()):
            alert = self.evaluate_regime(regime_name)
            self._latest_alerts[regime_name] = alert
            alerts.append(alert)
        return alerts
