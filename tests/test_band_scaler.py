"""Unit tests for band_scaler regime partitioning, affine invariance, and baseline sync."""

from __future__ import annotations

import unittest

from turbine_gear_health.accel_feed import AccelUnit, ChannelState, NormalizedAccelFrame
from turbine_gear_health.band_scaler import (
    OperatingRegime,
    RegimeBandScaler,
    ScalerError,
    ScalerErrorCode,
)
from turbine_gear_health.runtime import default_baseline_for_turbine
from turbine_gear_health.turbine_vault import GearboxBaseline


class TestBandScaler(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = default_baseline_for_turbine("WTG-BAND-1")

    def test_regime_classification_across_wind_and_rpm_bands(self) -> None:
        scaler = RegimeBandScaler(self.baseline)
        self.assertEqual(scaler.classify_regime(5.0, 8.5), OperatingRegime.LOW_WIND)
        self.assertEqual(scaler.classify_regime(10.0, 14.0), OperatingRegime.RATED_WIND)
        self.assertEqual(scaler.classify_regime(17.5, 19.0), OperatingRegime.HIGH_WIND)

    def test_affine_scale_and_shift_invariance(self) -> None:
        gain = 4.25
        offset = 120.5
        transformed = RegimeBandScaler.affine_transform_baseline(
            self.baseline, gain=gain, offset=offset
        )
        s_orig = RegimeBandScaler(self.baseline)
        s_aff = RegimeBandScaler(transformed)

        samples = [
            (2.1, 5.2, 8.5),
            (3.9, 10.4, 14.2),
            (6.1, 16.5, 18.4),
            (1.6, 4.8, 8.1),
            (4.4, 11.2, 14.8),
        ]
        for idx, (val, wind, rpm) in enumerate(samples, 1):
            f1 = NormalizedAccelFrame("WTG-BAND-1", idx, 1000 * idx, val, AccelUnit.MPS2, wind, rpm, ChannelState.OK)
            f2 = NormalizedAccelFrame(
                "WTG-BAND-1", idx, 1000 * idx, gain * val + offset, AccelUnit.MPS2, wind, rpm, ChannelState.OK
            )
            r1 = s_orig.scale_frame(f1)
            r2 = s_aff.scale_frame(f2)
            assert r1 is not None and r2 is not None
            self.assertEqual(r1.regime, r2.regime)
            self.assertAlmostEqual(r1.normalized_z, r2.normalized_z, places=10)

    def test_no_cross_regime_leakage_in_online_statistics(self) -> None:
        scaler = RegimeBandScaler(self.baseline)
        # Feed extreme values only into HIGH_WIND.
        for i in range(1, 12):
            f_high = NormalizedAccelFrame("WTG-BAND-1", i, 1000 * i, 15.0 + i * 0.1, AccelUnit.MPS2, 18.0, 19.0, ChannelState.OK)
            scaler.scale_frame(f_high)
        # Feed calm values into LOW_WIND.
        for i in range(12, 20):
            f_low = NormalizedAccelFrame("WTG-BAND-1", i, 1000 * i, 1.85, AccelUnit.MPS2, 5.0, 8.5, ChannelState.OK)
            scaler.scale_frame(f_low)

        low_stats = scaler.regime_statistics(OperatingRegime.LOW_WIND)
        high_stats = scaler.regime_statistics(OperatingRegime.HIGH_WIND)
        rated_stats = scaler.regime_statistics(OperatingRegime.RATED_WIND)
        self.assertAlmostEqual(low_stats.mean, 1.85, places=6)
        self.assertGreater(high_stats.mean, 15.0)
        self.assertEqual(rated_stats.count, 0)

    def test_missing_returns_none_and_clipped_does_not_poison_regime_stats(self) -> None:
        scaler = RegimeBandScaler(self.baseline)
        f_ok = NormalizedAccelFrame("WTG-BAND-1", 1, 1000, 3.2, AccelUnit.MPS2, 10.0, 14.0, ChannelState.OK)
        f_miss = NormalizedAccelFrame("WTG-BAND-1", 2, 2000, None, AccelUnit.MPS2, 10.0, 14.0, ChannelState.MISSING)
        f_clip = NormalizedAccelFrame("WTG-BAND-1", 3, 3000, 210.0, AccelUnit.MPS2, 10.0, 14.0, ChannelState.SENSOR_CLIPPED)

        self.assertIsNotNone(scaler.scale_frame(f_ok))
        self.assertIsNone(scaler.scale_frame(f_miss))
        clip_res = scaler.scale_frame(f_clip)
        self.assertIsNotNone(clip_res)
        stats = scaler.regime_statistics(OperatingRegime.RATED_WIND)
        self.assertEqual(stats.count, 1)
        self.assertAlmostEqual(stats.mean, 3.2, places=6)

    def test_sync_baseline_resets_online_accumulators_on_version_change(self) -> None:
        scaler = RegimeBandScaler(self.baseline)
        for i in range(5):
            scaler.scale_frame(
                NormalizedAccelFrame("WTG-BAND-1", i, 1000 + i * 100, 3.5, AccelUnit.MPS2, 10.0, 14.0, ChannelState.OK)
            )
        self.assertEqual(scaler.regime_statistics(OperatingRegime.RATED_WIND).count, 5)

        v2 = GearboxBaseline(
            turbine_id=self.baseline.turbine_id,
            baseline_id="BL-V2",
            version=2,
            revision=2,
            calibration_slope=self.baseline.calibration_slope,
            calibration_intercept=self.baseline.calibration_intercept,
            calibration_temperature=self.baseline.calibration_temperature,
            ood_z_threshold=self.baseline.ood_z_threshold,
            regimes=self.baseline.regimes,
        )
        changed = scaler.sync_baseline(v2)
        self.assertTrue(changed)
        self.assertEqual(scaler.active_baseline_version, 2)
        self.assertEqual(scaler.regime_statistics(OperatingRegime.RATED_WIND).count, 0)

    def test_expected_version_mismatch_raises_error(self) -> None:
        scaler = RegimeBandScaler(self.baseline)
        frame = NormalizedAccelFrame("WTG-BAND-1", 1, 1000, 3.2, AccelUnit.MPS2, 10.0, 14.0, ChannelState.OK)
        with self.assertRaises(ScalerError) as ctx:
            scaler.scale_frame(frame, expected_version=99)
        self.assertEqual(ctx.exception.code, ScalerErrorCode.BASELINE_VERSION_MISMATCH)

    def test_invalid_affine_gain_rejected(self) -> None:
        with self.assertRaises(ScalerError) as ctx:
            RegimeBandScaler.affine_transform_baseline(self.baseline, gain=-1.0, offset=0.0)
        self.assertEqual(ctx.exception.code, ScalerErrorCode.INVALID_TRANSFORM)


if __name__ == "__main__":
    unittest.main()
