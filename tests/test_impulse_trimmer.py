"""Unit tests for impulse_trimmer EMI spike suppression vs sustained degradation."""

from __future__ import annotations

import math
import random
import unittest

from turbine_gear_health.accel_feed import ChannelState
from turbine_gear_health.impulse_trimmer import (
    ImpulseKind,
    StreamingImpulseTrimmer,
    TrimmerConfig,
    TrimmerError,
    TrimmerErrorCode,
)


class TestImpulseTrimmer(unittest.TestCase):
    def _warm_trimmer(self, trimmer: StreamingImpulseTrimmer, count: int = 20) -> None:
        rng = random.Random(101)
        for idx in range(count):
            trimmer.process(rng.gauss(0.0, 0.45), seq=idx, ts_ms=1000 + idx * 100)

    def test_transient_emi_spike_suppressed_without_poisoning_window(self) -> None:
        trimmer = StreamingImpulseTrimmer(TrimmerConfig(window_size=32, huber_delta=2.5))
        self._warm_trimmer(trimmer, 24)
        spike = trimmer.process(85.0, seq=25, ts_ms=4000)
        self.assertEqual(spike.kind, ImpulseKind.TRANSIENT_EMI_SPIKE)
        self.assertTrue(spike.is_suppressed)
        self.assertLess(spike.trimmed_value, 5.0)
        self.assertLess(spike.huber_weight, 0.1)

        # Following clean reading remains clean and center has not drifted toward 85.0.
        after = trimmer.process(0.1, seq=26, ts_ms=4100)
        self.assertEqual(after.kind, ImpulseKind.CLEAN)
        self.assertLess(abs(after.robust_center), 0.5)

    def test_sustained_bearing_degradation_passes_through_after_confirmation(self) -> None:
        trimmer = StreamingImpulseTrimmer(
            TrimmerConfig(
                window_size=32,
                sustained_z_threshold=2.2,
                sustained_confirm_count=4,
            )
        )
        self._warm_trimmer(trimmer, 24)
        outputs = [
            trimmer.process(4.8 + 0.3 * i, seq=30 + i, ts_ms=5000 + i * 100)
            for i in range(6)
        ]
        # First frames may be dampened as potential transients, then confirmed as sustained.
        self.assertEqual(outputs[-1].kind, ImpulseKind.SUSTAINED_DEGRADATION)
        self.assertFalse(outputs[-1].is_suppressed)
        self.assertAlmostEqual(outputs[-1].trimmed_value, outputs[-1].raw_value, places=6)
        self.assertGreaterEqual(outputs[-1].consecutive_elevated, 4)

    def test_bounded_memory_window_never_exceeds_configured_limit(self) -> None:
        trimmer = StreamingImpulseTrimmer(TrimmerConfig(window_size=24))
        rng = random.Random(202)
        for i in range(1200):
            val = 60.0 if i % 40 == 0 else rng.gauss(0.0, 0.5)
            out = trimmer.process(val, seq=i, ts_ms=1000 + i * 50)
            self.assertLessEqual(out.window_fill, 24)
        stats = trimmer.stats_snapshot()
        self.assertLessEqual(stats.max_observed_window_len, 24)
        self.assertGreater(stats.transient_spikes_suppressed, 15)

    def test_clipped_saturation_isolated_from_rolling_window(self) -> None:
        trimmer = StreamingImpulseTrimmer(TrimmerConfig(window_size=24))
        self._warm_trimmer(trimmer, 15)
        before_fill = trimmer.window_length
        res = trimmer.process(
            220.0,
            seq=99,
            ts_ms=9000,
            channel_state=ChannelState.SENSOR_CLIPPED.value,
        )
        self.assertEqual(res.kind, ImpulseKind.CLIPPED_SATURATION)
        self.assertTrue(res.is_suppressed)
        self.assertEqual(trimmer.window_length, before_fill)
        self.assertEqual(trimmer.stats_snapshot().clipped_events, 1)

    def test_flat_zero_variance_channel_does_not_divide_by_zero(self) -> None:
        trimmer = StreamingImpulseTrimmer(TrimmerConfig(window_size=16))
        for i in range(12):
            res = trimmer.process(1.0, seq=i, ts_ms=1000 + i * 100)
            self.assertTrue(math.isfinite(res.trimmed_value))
            self.assertEqual(res.kind, ImpulseKind.CLEAN)
        spike = trimmer.process(25.0, seq=13, ts_ms=2300)
        self.assertEqual(spike.kind, ImpulseKind.TRANSIENT_EMI_SPIKE)
        self.assertTrue(math.isfinite(spike.residual_z))

    def test_non_finite_input_raises_trimmer_error(self) -> None:
        trimmer = StreamingImpulseTrimmer()
        with self.assertRaises(TrimmerError) as ctx:
            trimmer.process(math.nan)
        self.assertEqual(ctx.exception.code, TrimmerErrorCode.NON_FINITE_INPUT)

    def test_reset_clears_window_and_counters(self) -> None:
        trimmer = StreamingImpulseTrimmer(TrimmerConfig(window_size=16))
        self._warm_trimmer(trimmer, 12)
        trimmer.process(90.0, seq=20, ts_ms=4000)
        trimmer.reset()
        stats = trimmer.stats_snapshot()
        self.assertEqual(trimmer.window_length, 0)
        self.assertEqual(stats.processed_total, 0)
        self.assertEqual(stats.transient_spikes_suppressed, 0)


if __name__ == "__main__":
    unittest.main()
