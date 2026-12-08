"""Unit tests for accel_feed unit harmonization, tri-state channels, and bounded reordering."""

from __future__ import annotations

import math
import unittest

from turbine_gear_health.accel_feed import (
    AccelFeedProcessor,
    AccelUnit,
    ChannelState,
    FeedConfig,
    FeedError,
    FeedErrorCode,
    RawAccelFrame,
)


class TestAccelFeed(unittest.TestCase):
    def test_unit_harmonization_g_and_mps2(self) -> None:
        proc = AccelFeedProcessor(FeedConfig(gravity_mps2=9.80665, watermark_delay_ms=0))
        f_g = RawAccelFrame("WTG-1", 1, 1000, 0.5, "g", 9.0, 13.5, "OK")
        f_m = RawAccelFrame("WTG-1", 2, 2000, 4.903325, "m/s^2", 9.1, 13.6, "OK")
        out = proc.ingest_batch([f_g, f_m]) + proc.flush()
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].original_unit, AccelUnit.G)
        self.assertEqual(out[1].original_unit, AccelUnit.MPS2)
        self.assertAlmostEqual(out[0].accel_mps2 or 0.0, 4.903325, places=6)
        self.assertAlmostEqual(out[0].accel_mps2 or 0.0, out[1].accel_mps2 or 0.0, places=6)

    def test_tri_state_missing_zero_and_clipped_distinction(self) -> None:
        proc = AccelFeedProcessor(FeedConfig(clip_limit_mps2=180.0, watermark_delay_ms=0))
        frames = [
            RawAccelFrame("WTG-1", 1, 1000, None, "m/s^2", 8.0, 12.0, "MISSING"),
            RawAccelFrame("WTG-1", 2, 2000, math.nan, "m/s^2", 8.0, 12.0, "OK"),
            RawAccelFrame("WTG-1", 3, 3000, 0.0, "m/s^2", 3.2, 6.0, "OK"),
            RawAccelFrame("WTG-1", 4, 4000, 20.0, "g", 10.0, 14.0, "OK"),
        ]
        out = proc.ingest_batch(frames) + proc.flush()
        self.assertEqual(out[0].state, ChannelState.MISSING)
        self.assertIsNone(out[0].accel_mps2)
        self.assertFalse(out[0].is_usable_for_moments())
        self.assertEqual(out[1].state, ChannelState.MISSING)
        self.assertEqual(out[2].state, ChannelState.ZERO_READING)
        self.assertEqual(out[2].accel_mps2, 0.0)
        self.assertTrue(out[2].is_usable_for_moments())
        self.assertEqual(out[3].state, ChannelState.SENSOR_CLIPPED)
        self.assertFalse(out[3].is_usable_for_moments())
        metrics = proc.metrics_snapshot()
        self.assertEqual(metrics.missing_count, 2)
        self.assertEqual(metrics.zero_reading_count, 1)
        self.assertEqual(metrics.clipped_count, 1)

    def test_out_of_order_reordering_within_watermark(self) -> None:
        proc = AccelFeedProcessor(FeedConfig(watermark_delay_ms=2000))
        frames = [
            RawAccelFrame("WTG-1", 3, 3000, 3.3, "m/s^2", 9.0, 13.0, "OK"),
            RawAccelFrame("WTG-1", 1, 1000, 3.1, "m/s^2", 9.0, 13.0, "OK"),
            RawAccelFrame("WTG-1", 2, 2000, 3.2, "m/s^2", 9.0, 13.0, "OK"),
            RawAccelFrame("WTG-1", 4, 6000, 3.4, "m/s^2", 9.0, 13.0, "OK"),
        ]
        ready = proc.ingest_batch(frames)
        rest = proc.flush()
        ordered = ready + rest
        self.assertEqual([f.seq for f in ordered], [1, 2, 3, 4])
        self.assertGreaterEqual(proc.metrics_snapshot().late_reordered_count, 2)

    def test_extremely_late_frame_quarantined_after_watermark(self) -> None:
        proc = AccelFeedProcessor(FeedConfig(watermark_delay_ms=1000))
        proc.ingest(RawAccelFrame("WTG-1", 1, 5000, 3.0, "m/s^2", 9.0, 13.0, "OK"))
        proc.ingest(RawAccelFrame("WTG-1", 2, 8000, 3.1, "m/s^2", 9.0, 13.0, "OK"))
        # Watermark is now 7000; seq 1 (ts=5000) was emitted. Arrive at ts=4000 -> dropped.
        late = proc.ingest(RawAccelFrame("WTG-1", 3, 4000, 3.2, "m/s^2", 9.0, 13.0, "OK"))
        self.assertEqual(late, [])
        metrics = proc.metrics_snapshot()
        self.assertEqual(metrics.dropped_late_count, 1)
        quarantined = proc.quarantined_events()
        self.assertEqual(quarantined[-1].code, FeedErrorCode.LATE_FRAME_DROPPED)

    def test_bounded_buffer_evicts_oldest_on_overflow(self) -> None:
        proc = AccelFeedProcessor(FeedConfig(max_buffer_frames=4, watermark_delay_ms=50000))
        for i in range(1, 9):
            proc.ingest(RawAccelFrame("WTG-1", i, 10000 + i * 100, 3.0, "m/s^2", 9.0, 13.0, "OK"))
        metrics = proc.metrics_snapshot()
        self.assertEqual(metrics.buffered_count, 4)
        self.assertEqual(metrics.evicted_overflow_count, 4)
        drained = proc.flush()
        self.assertEqual([f.seq for f in drained], [5, 6, 7, 8])

    def test_duplicate_sequence_suppression(self) -> None:
        proc = AccelFeedProcessor(FeedConfig(watermark_delay_ms=0))
        frame = RawAccelFrame("WTG-1", 10, 5000, 2.5, "m/s^2", 8.0, 12.0, "OK")
        first = proc.ingest(frame)
        dup = proc.ingest(frame)
        self.assertEqual(len(first), 1)
        self.assertEqual(len(dup), 0)
        self.assertEqual(proc.metrics_snapshot().duplicate_seq_count, 1)

    def test_invalid_unit_and_timestamp_raise_typed_errors(self) -> None:
        proc = AccelFeedProcessor()
        with self.assertRaises(FeedError) as ctx_unit:
            proc.ingest(RawAccelFrame("WTG-1", 1, 1000, 1.0, "km/h", 9.0, 13.0, "OK"))
        self.assertEqual(ctx_unit.exception.code, FeedErrorCode.UNSUPPORTED_UNIT)

        with self.assertRaises(FeedError) as ctx_ts:
            proc.ingest(RawAccelFrame("WTG-1", 2, 0, 1.0, "g", 9.0, 13.0, "OK"))
        self.assertEqual(ctx_ts.exception.code, FeedErrorCode.INVALID_TIMESTAMP)


if __name__ == "__main__":
    unittest.main()
