"""Unit tests for robust_moments catastrophic cancellation immunity and chunk merging."""

from __future__ import annotations

import math
import random
import statistics
import unittest

from turbine_gear_health.robust_moments import (
    CentroidDigest,
    MomentConfig,
    MomentError,
    MomentErrorCode,
    MomentQuality,
    OnlineMomentAccumulator,
)


class TestRobustMoments(unittest.TestCase):
    def test_huge_dc_offset_no_catastrophic_cancellation(self) -> None:
        base_offset = 1e9
        deltas = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        acc = OnlineMomentAccumulator()
        acc.update_many(base_offset + d for d in deltas)
        snap = acc.snapshot()
        expected_var = statistics.variance(deltas)
        self.assertEqual(snap.count, 10)
        self.assertAlmostEqual(snap.mean - base_offset, 5.5, places=6)
        self.assertAlmostEqual(snap.variance, expected_var, places=9)
        self.assertAlmostEqual(snap.std, math.sqrt(expected_var), places=9)
        self.assertEqual(snap.quality, MomentQuality.HEALTHY)

    def test_zero_variance_flat_channel_safe_z_scores(self) -> None:
        acc = OnlineMomentAccumulator()
        acc.update_many([42.5] * 25)
        snap = acc.snapshot()
        self.assertEqual(snap.quality, MomentQuality.FLAT_CHANNEL)
        self.assertEqual(snap.variance, 0.0)
        self.assertEqual(snap.std, 0.0)
        self.assertEqual(snap.mad_est, 0.0)
        self.assertEqual(acc.z_score(42.5), 0.0)
        self.assertEqual(acc.z_score(100.0), 0.0)
        self.assertEqual(acc.robust_z_score(100.0), 0.0)

    def test_order_and_chunk_merge_invariance(self) -> None:
        rng = random.Random(42)
        data = [1e7 + rng.gauss(0.0, 3.2) for _ in range(180)]
        single = OnlineMomentAccumulator()
        single.update_many(data)
        s_snap = single.snapshot()

        permuted = list(data)
        rng.shuffle(permuted)
        chunks = [permuted[:31], permuted[31:97], permuted[97:135], permuted[135:]]
        merged = OnlineMomentAccumulator()
        for chunk in chunks:
            part = OnlineMomentAccumulator()
            part.update_many(chunk)
            merged = merged.merge(part)
        m_snap = merged.snapshot()

        self.assertEqual(s_snap.count, m_snap.count)
        self.assertAlmostEqual(s_snap.mean, m_snap.mean, places=6)
        self.assertAlmostEqual(s_snap.variance, m_snap.variance, places=7)
        self.assertEqual(s_snap.min_val, m_snap.min_val)
        self.assertEqual(s_snap.max_val, m_snap.max_val)

    def test_empty_and_single_sample_quality_states(self) -> None:
        acc = OnlineMomentAccumulator()
        empty = acc.snapshot()
        self.assertEqual(empty.quality, MomentQuality.EMPTY)
        self.assertIsNone(empty.min_val)
        self.assertEqual(acc.z_score(1.0), 0.0)

        acc.update(3.5)
        single = acc.snapshot()
        self.assertEqual(single.quality, MomentQuality.SINGLE_SAMPLE)
        self.assertEqual(single.variance, 0.0)
        self.assertEqual(single.mean, 3.5)

    def test_robust_median_and_mad_resist_extreme_outliers(self) -> None:
        clean = [3.0 + (i % 5) * 0.1 for i in range(60)]
        polluted = clean + [500.0, -400.0]
        acc = OnlineMomentAccumulator()
        acc.update_many(polluted)
        snap = acc.snapshot()
        # Mean/std explode, while median and MAD stay close to clean core.
        self.assertGreater(snap.std, 50.0)
        self.assertLess(abs(snap.median_est - 3.2), 0.2)
        self.assertLess(snap.mad_est, 1.0)

    def test_centroid_digest_bounded_memory_under_large_stream(self) -> None:
        digest = CentroidDigest(max_centroids=32)
        rng = random.Random(7)
        for _ in range(2000):
            digest.add(rng.gauss(10.0, 2.0))
        self.assertLessEqual(digest.centroid_count, 64)
        self.assertAlmostEqual(digest.quantile(0.5), 10.0, delta=0.35)

    def test_non_finite_input_raises_moment_error(self) -> None:
        acc = OnlineMomentAccumulator(MomentConfig())
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(MomentError) as ctx:
                acc.update(bad)
            self.assertEqual(ctx.exception.code, MomentErrorCode.NON_FINITE_VALUE)


if __name__ == "__main__":
    unittest.main()
