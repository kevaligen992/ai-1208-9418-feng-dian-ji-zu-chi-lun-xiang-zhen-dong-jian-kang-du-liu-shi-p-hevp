"""Unit tests for health_calibrator overflow-safe probabilities and OOD detection."""

from __future__ import annotations

import math
import unittest

from turbine_gear_health.band_scaler import OperatingRegime, ScaledVibration
from turbine_gear_health.health_calibrator import (
    CalibratorError,
    CalibratorErrorCode,
    HealthRiskCalibrator,
    OodReason,
    safe_log_sigmoid,
    safe_sigmoid,
    safe_softmax,
)
from turbine_gear_health.impulse_trimmer import ImpulseKind, TrimmedReading
from turbine_gear_health.runtime import default_baseline_for_turbine
from turbine_gear_health.turbine_vault import GearboxBaseline


class TestHealthCalibrator(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = default_baseline_for_turbine("WTG-CAL-1")
        self.calibrator = HealthRiskCalibrator(self.baseline)

    def _make_scaled(self, z: float, version: int = 1) -> ScaledVibration:
        return ScaledVibration(
            turbine_id="WTG-CAL-1",
            seq=1,
            ts_ms=1000,
            baseline_version=version,
            regime=OperatingRegime.RATED_WIND,
            raw_accel_mps2=3.2 + z * 0.68,
            normalized_z=z,
            online_z=z,
            baseline_center=3.2,
            baseline_scale=0.68,
            online_regime_mean=3.2,
            online_regime_std=0.68,
            regime_sample_count=20,
            channel_state="OK",
            wind_mps=10.0,
            rpm=14.0,
        )

    def _make_trimmed(
        self,
        raw_z: float,
        trimmed_z: float,
        kind: ImpulseKind = ImpulseKind.CLEAN,
        consecutive: int = 0,
        suppressed: bool = False,
    ) -> TrimmedReading:
        return TrimmedReading(
            turbine_id="WTG-CAL-1",
            seq=1,
            ts_ms=1000,
            raw_value=raw_z,
            trimmed_value=trimmed_z,
            robust_center=0.0,
            robust_scale=1.0,
            residual_z=raw_z,
            huber_weight=1.0 if not suppressed else 0.1,
            kind=kind,
            consecutive_elevated=consecutive,
            is_suppressed=suppressed,
            window_fill=24,
        )

    def test_extreme_logits_sigmoid_and_log_sigmoid_never_overflow_or_underflow(self) -> None:
        self.assertEqual(safe_sigmoid(1000.0), 1.0)
        self.assertEqual(safe_sigmoid(-1000.0), 0.0)
        self.assertAlmostEqual(safe_sigmoid(0.0), 0.5, places=12)
        self.assertEqual(safe_log_sigmoid(1000.0), 0.0)
        self.assertAlmostEqual(safe_log_sigmoid(-1000.0), -1000.0, places=9)
        self.assertTrue(math.isfinite(safe_log_sigmoid(-5000.0)))

    def test_extreme_logits_softmax_preserves_simplex(self) -> None:
        probs_hi = safe_softmax([1000.0, 999.0, 998.0, -1000.0])
        probs_lo = safe_softmax([-1000.0, -1001.0, -1002.0, -1003.0])
        self.assertAlmostEqual(sum(probs_hi), 1.0, places=12)
        self.assertAlmostEqual(sum(probs_lo), 1.0, places=12)
        self.assertGreater(probs_hi[0], probs_hi[1])
        self.assertGreater(probs_lo[0], probs_lo[1])
        self.assertTrue(all(0.0 <= p <= 1.0 and math.isfinite(p) for p in probs_hi + probs_lo))

    def test_monotonic_risk_increase_with_severity(self) -> None:
        r_low, h_low, _ = self.calibrator.calibrate_raw_score(0.2)
        r_mid, h_mid, _ = self.calibrator.calibrate_raw_score(2.5)
        r_high, h_high, _ = self.calibrator.calibrate_raw_score(6.0)
        self.assertLess(r_low, r_mid)
        self.assertLess(r_mid, r_high)
        self.assertGreater(h_low, h_mid)
        self.assertGreater(h_mid, h_high)

    def test_transient_emi_spike_risk_stays_bounded_while_sustained_wear_escalates(self) -> None:
        emi = self.calibrator.calibrate(
            self._make_scaled(45.0),
            self._make_trimmed(45.0, 2.5, ImpulseKind.TRANSIENT_EMI_SPIKE, 1, True),
        )
        sustained = self.calibrator.calibrate(
            self._make_scaled(4.5),
            self._make_trimmed(4.5, 4.5, ImpulseKind.SUSTAINED_DEGRADATION, 5, False),
        )
        self.assertLess(emi.failure_risk, 0.65)
        self.assertGreater(sustained.failure_risk, 0.90)
        self.assertTrue(sustained.ood_flag)
        self.assertEqual(sustained.ood_reason, OodReason.SUSTAINED_RESIDUAL_EXCURSION)

    def test_ood_flagging_on_extreme_z_and_sensor_clipping(self) -> None:
        ood_z = self.calibrator.calibrate(
            self._make_scaled(8.5),
            self._make_trimmed(8.5, 8.5, ImpulseKind.CLEAN, 0, False),
        )
        self.assertTrue(ood_z.ood_flag)
        self.assertEqual(ood_z.ood_reason, OodReason.EXTREME_VIBRATION_Z)

        clipped = self.calibrator.calibrate(
            self._make_scaled(30.0),
            self._make_trimmed(30.0, 2.5, ImpulseKind.CLIPPED_SATURATION, 0, True),
        )
        self.assertTrue(clipped.ood_flag)
        self.assertEqual(clipped.ood_reason, OodReason.SENSOR_CLIPPED)

    def test_baseline_version_mismatch_rejected(self) -> None:
        stale_scaled = self._make_scaled(1.0, version=99)
        trimmed = self._make_trimmed(1.0, 1.0)
        with self.assertRaises(CalibratorError) as ctx:
            self.calibrator.calibrate(stale_scaled, trimmed)
        self.assertEqual(ctx.exception.code, CalibratorErrorCode.BASELINE_VERSION_MISMATCH)

    def test_sync_baseline_updates_version_and_resets_counters(self) -> None:
        self.calibrator.calibrate(self._make_scaled(0.5), self._make_trimmed(0.5, 0.5))
        self.assertEqual(self.calibrator.calibrated_count, 1)
        v2 = GearboxBaseline(
            turbine_id=self.baseline.turbine_id,
            baseline_id="BL-CAL-V2",
            version=2,
            revision=2,
            calibration_slope=1.3,
            calibration_intercept=-2.0,
            calibration_temperature=1.2,
            ood_z_threshold=5.5,
            regimes=self.baseline.regimes,
        )
        self.assertTrue(self.calibrator.sync_baseline(v2))
        self.assertEqual(self.calibrator.active_baseline_version, 2)
        self.assertEqual(self.calibrator.calibrated_count, 0)


if __name__ == "__main__":
    unittest.main()
