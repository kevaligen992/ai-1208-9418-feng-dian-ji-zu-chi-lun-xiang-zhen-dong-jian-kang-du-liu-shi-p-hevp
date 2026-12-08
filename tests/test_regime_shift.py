"""Unit tests for regime_shift sliding-window drift monitoring and empty-bin safety."""

from __future__ import annotations

import math
import random
import unittest

from turbine_gear_health.band_scaler import OperatingRegime, ScaledVibration
from turbine_gear_health.regime_shift import (
    RegimeShiftMonitor,
    ShiftConfig,
    ShiftError,
    ShiftErrorCode,
    ShiftLevel,
)
from turbine_gear_health.runtime import default_baseline_for_turbine
from turbine_gear_health.turbine_vault import GearboxBaseline


class TestRegimeShift(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = default_baseline_for_turbine("WTG-SHIFT-1")
        self.monitor = RegimeShiftMonitor(
            self.baseline,
            ShiftConfig(window_size=48, min_samples=12),
        )

    def _scaled(
        self,
        z: float,
        regime: OperatingRegime = OperatingRegime.RATED_WIND,
        seq: int = 1,
        version: int = 1,
    ) -> ScaledVibration:
        return ScaledVibration(
            turbine_id="WTG-SHIFT-1",
            seq=seq,
            ts_ms=1000 + seq * 100,
            baseline_version=version,
            regime=regime,
            raw_accel_mps2=3.2 + z * 0.68,
            normalized_z=z,
            online_z=z,
            baseline_center=3.2,
            baseline_scale=0.68,
            online_regime_mean=3.2,
            online_regime_std=0.68,
            regime_sample_count=seq,
            channel_state="OK",
            wind_mps=10.0,
            rpm=14.0,
        )

    def test_in_distribution_samples_emit_none_shift_level(self) -> None:
        rng = random.Random(303)
        alert = None
        for i in range(40):
            z = rng.gauss(0.0, 1.0)
            alert = self.monitor.observe(self._scaled(z, seq=i + 1))
        assert alert is not None
        self.assertEqual(alert.level, ShiftLevel.NONE)
        self.assertLess(alert.shift_score, 0.12)
        self.assertTrue(math.isfinite(alert.psi_score))

    def test_empty_bins_produce_finite_smoothed_psi_and_js(self) -> None:
        # All samples land in the exact same upper bin -> 7 of 8 bins are empty!
        alert = None
        for i in range(25):
            alert = self.monitor.observe(self._scaled(4.5, seq=i + 1))
        assert alert is not None
        self.assertGreaterEqual(alert.empty_bin_count, 6)
        self.assertTrue(math.isfinite(alert.psi_score))
        self.assertTrue(math.isfinite(alert.js_divergence))
        self.assertTrue(math.isfinite(alert.ks_distance))
        self.assertIn(alert.level, (ShiftLevel.ALERT, ShiftLevel.CRITICAL))

    def test_single_regime_degeneracy_does_not_false_alarm_idle_regimes(self) -> None:
        rng = random.Random(404)
        for i in range(30):
            self.monitor.observe(
                self._scaled(rng.gauss(0.0, 1.0), regime=OperatingRegime.RATED_WIND, seq=i + 1)
            )
        alerts = {a.regime: a for a in self.monitor.current_alerts()}
        self.assertEqual(alerts["LOW_WIND"].window_samples, 0)
        self.assertEqual(alerts["LOW_WIND"].level, ShiftLevel.NONE)
        self.assertTrue(alerts["LOW_WIND"].is_single_regime_mode)
        self.assertEqual(alerts["HIGH_WIND"].window_samples, 0)
        self.assertEqual(alerts["HIGH_WIND"].level, ShiftLevel.NONE)
        self.assertEqual(alerts["RATED_WIND"].active_regime_count, 1)

    def test_graded_escalation_from_none_to_watch_to_critical(self) -> None:
        # Moderate mean shift (+1.4 sigma) vs severe shift (+3.8 sigma).
        m_mod = RegimeShiftMonitor(self.baseline, ShiftConfig(window_size=40, min_samples=12))
        rng = random.Random(505)
        mod_alert = None
        for i in range(36):
            mod_alert = m_mod.observe(self._scaled(1.4 + rng.gauss(0.0, 0.6), seq=i + 1))
        assert mod_alert is not None
        self.assertIn(mod_alert.level, (ShiftLevel.WATCH, ShiftLevel.ALERT))

        m_sev = RegimeShiftMonitor(self.baseline, ShiftConfig(window_size=40, min_samples=12))
        sev_alert = None
        for i in range(36):
            sev_alert = m_sev.observe(self._scaled(4.2 + rng.gauss(0.0, 0.3), seq=i + 1))
        assert sev_alert is not None
        self.assertEqual(sev_alert.level, ShiftLevel.CRITICAL)
        self.assertGreater(sev_alert.shift_score, mod_alert.shift_score)

    def test_sliding_window_recovers_after_transient_drift_clears(self) -> None:
        mon = RegimeShiftMonitor(self.baseline, ShiftConfig(window_size=24, min_samples=12))
        for i in range(24):
            mon.observe(self._scaled(4.5, seq=i + 1))
        self.assertEqual(mon.evaluate_regime("RATED_WIND").level, ShiftLevel.CRITICAL)

        rng = random.Random(606)
        for i in range(24, 60):
            mon.observe(self._scaled(rng.gauss(0.0, 1.0), seq=i + 1))
        recovered = mon.evaluate_regime("RATED_WIND")
        self.assertEqual(recovered.level, ShiftLevel.NONE)

    def test_sync_baseline_clears_old_version_windows(self) -> None:
        for i in range(20):
            self.monitor.observe(self._scaled(4.5, seq=i + 1))
        self.assertEqual(self.monitor.evaluate_regime("RATED_WIND").window_samples, 20)

        v2 = GearboxBaseline(
            turbine_id=self.baseline.turbine_id,
            baseline_id="BL-SHIFT-V2",
            version=2,
            revision=2,
            calibration_slope=self.baseline.calibration_slope,
            calibration_intercept=self.baseline.calibration_intercept,
            calibration_temperature=self.baseline.calibration_temperature,
            ood_z_threshold=self.baseline.ood_z_threshold,
            regimes=self.baseline.regimes,
        )
        self.assertTrue(self.monitor.sync_baseline(v2))
        self.assertEqual(self.monitor.active_baseline_version, 2)
        self.assertEqual(self.monitor.evaluate_regime("RATED_WIND").window_samples, 0)

    def test_baseline_version_mismatch_and_non_finite_sample_rejected(self) -> None:
        with self.assertRaises(ShiftError) as ctx_v:
            self.monitor.observe(self._scaled(0.5, version=9))
        self.assertEqual(ctx_v.exception.code, ShiftErrorCode.BASELINE_VERSION_MISMATCH)

        with self.assertRaises(ShiftError) as ctx_nan:
            self.monitor.observe(self._scaled(0.5), trimmed_z=math.nan)
        self.assertEqual(ctx_nan.exception.code, ShiftErrorCode.NON_FINITE_SAMPLE)


if __name__ == "__main__":
    unittest.main()
