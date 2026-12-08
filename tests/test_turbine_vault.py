"""Unit tests for turbine_vault SQLite WAL persistence, optimistic locking, rollback, and harnesses."""

from __future__ import annotations

from pathlib import Path
import random
import tempfile
import unittest

from turbine_gear_health.runtime import default_baseline_for_turbine
from turbine_gear_health.turbine_vault import (
    BenchmarkHarness,
    FuzzHarness,
    GearboxBaseline,
    InspectionSnapshot,
    TurbineVaultStore,
    VaultError,
    VaultErrorCode,
)


class TestTurbineVault(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "vault.sqlite3"
        self.store = TurbineVaultStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_wal_mode_enabled_and_health_check_passes(self) -> None:
        hc = self.store.health_check()
        self.assertEqual(hc["status"], "ok")
        self.assertEqual(hc["journal_mode"].lower(), "wal")

    def test_optimistic_revision_lock_prevents_stale_baseline_overwrite(self) -> None:
        b1 = default_baseline_for_turbine("WTG-V-1")
        saved1 = self.store.publish_baseline(b1, expected_revision=None, actor="eng-a")
        self.assertEqual(saved1.version, 1)
        self.assertEqual(saved1.revision, 1)

        b2 = GearboxBaseline(
            turbine_id="WTG-V-1",
            baseline_id="BL-V2",
            version=2,
            revision=2,
            calibration_slope=1.25,
            calibration_intercept=-2.2,
            calibration_temperature=1.0,
            ood_z_threshold=5.8,
            regimes=b1.regimes,
            notes="Overhaul v2",
        )
        # Wrong expected_revision -> REVISION_CONFLICT.
        with self.assertRaises(VaultError) as ctx:
            self.store.publish_baseline(b2, expected_revision=99)
        self.assertEqual(ctx.exception.code, VaultErrorCode.REVISION_CONFLICT)

        saved2 = self.store.publish_baseline(b2, expected_revision=1, actor="eng-b")
        self.assertEqual(saved2.version, 2)
        self.assertEqual(saved2.revision, 2)

    def test_idempotent_snapshot_recording_deduplicates_retries(self) -> None:
        self.store.publish_baseline(default_baseline_for_turbine("WTG-V-2"))
        snap = InspectionSnapshot(
            snapshot_id="snap-001",
            turbine_id="WTG-V-2",
            baseline_version=1,
            idempotency_key="retry-key-42",
            ts_ms=1733600001000,
            regime="RATED_WIND",
            health_score=91.2,
            failure_risk=0.088,
            maint_tier="NORMAL",
            shift_level="NONE",
            ood_flag=False,
            details={"seq": 1},
        )
        first, created1 = self.store.record_snapshot(snap)
        dup_snap = InspectionSnapshot(
            snapshot_id="snap-002",
            turbine_id="WTG-V-2",
            baseline_version=1,
            idempotency_key="retry-key-42",
            ts_ms=1733600001000,
            regime="RATED_WIND",
            health_score=10.0,
            failure_risk=0.90,
            maint_tier="EMERGENCY_STOP",
            shift_level="CRITICAL",
            ood_flag=True,
            details={"seq": 1},
        )
        second, created2 = self.store.record_snapshot(dup_snap)
        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(first.snapshot_id, second.snapshot_id)
        self.assertEqual(len(self.store.query_snapshots("WTG-V-2", active_only=False)), 1)

    def test_baseline_upgrade_and_rollback_isolate_stale_snapshots_with_audit(self) -> None:
        b1 = default_baseline_for_turbine("WTG-V-3")
        s1 = self.store.publish_baseline(b1, expected_revision=None, actor="ops", reason="v1")
        self.assertEqual(self.store.get_active_activation_id("WTG-V-3"), 1)
        self.store.record_snapshot(
            InspectionSnapshot("s-v1", "WTG-V-3", 1, "k1", 1000, "RATED_WIND", 88.0, 0.12, "NORMAL", "NONE", False)
        )
        b2 = GearboxBaseline(
            turbine_id="WTG-V-3",
            baseline_id="BL-V2",
            version=2,
            revision=2,
            calibration_slope=1.3,
            calibration_intercept=-2.0,
            calibration_temperature=1.0,
            ood_z_threshold=5.5,
            regimes=b1.regimes,
        )
        s2 = self.store.publish_baseline(b2, expected_revision=s1.revision, actor="ops", reason="overhaul")
        self.assertEqual(self.store.get_active_activation_id("WTG-V-3"), 2)
        self.store.record_snapshot(
            InspectionSnapshot("s-v2", "WTG-V-3", 2, "k2", 2000, "RATED_WIND", 50.0, 0.50, "WATCH", "WATCH", False)
        )
        active_v2 = self.store.query_snapshots("WTG-V-3", active_only=True)
        self.assertEqual([x.snapshot_id for x in active_v2], ["s-v2"])
        self.assertEqual(active_v2[0].activation_id, 2)

        # Roll back to v1. The baseline *version* returns, but this is a brand-new
        # activation (revision 3). Pre-overhaul alert s-v1 must stay archive-only:
        # it can be queried via the full archive but must never re-enter the active view.
        rb = self.store.rollback_baseline("WTG-V-3", target_version=1, expected_revision=s2.revision, actor="ops", reason="revert")
        self.assertEqual(rb.version, 1)
        self.assertEqual(rb.revision, 3)
        self.assertEqual(self.store.get_active_activation_id("WTG-V-3"), 3)
        active_after_rb = self.store.query_snapshots("WTG-V-3", active_only=True)
        self.assertEqual(active_after_rb, [])

        # Both older generations remain available for audit/archive lookup only.
        archive = self.store.query_snapshots("WTG-V-3", active_only=False)
        self.assertEqual({x.snapshot_id for x in archive}, {"s-v1", "s-v2"})
        self.assertTrue(all(x.is_superseded for x in archive))
        self.assertEqual({x.activation_id for x in archive}, {1, 2})

        # Fresh snapshots under the rollback activation belong to activation 3 and are active.
        self.store.record_snapshot(
            InspectionSnapshot("s-v1-rb", "WTG-V-3", 1, "k3", 3000, "RATED_WIND", 70.0, 0.30, "WATCH", "NONE", False)
        )
        active_post_rollback = self.store.query_snapshots("WTG-V-3", active_only=True)
        self.assertEqual([x.snapshot_id for x in active_post_rollback], ["s-v1-rb"])
        self.assertEqual(active_post_rollback[0].activation_id, 3)

        audit = self.store.get_audit_log("WTG-V-3")
        self.assertEqual(audit[0].action, "ROLLBACK")
        self.assertEqual(audit[0].from_version, 2)
        self.assertEqual(audit[0].to_version, 1)

    def test_rollback_missing_version_raises_not_found(self) -> None:
        s1 = self.store.publish_baseline(default_baseline_for_turbine("WTG-V-4"))
        with self.assertRaises(VaultError) as ctx:
            self.store.rollback_baseline("WTG-V-4", target_version=99, expected_revision=s1.revision)
        self.assertEqual(ctx.exception.code, VaultErrorCode.ROLLBACK_TARGET_NOT_FOUND)

    def test_benchmark_harness_measures_latency_and_tracemalloc_memory(self) -> None:
        harness = BenchmarkHarness()
        sink: list[int] = []
        report = harness.run(items=200, step_fn=lambda i: sink.append(i & 0xFF), warmup=10)
        self.assertEqual(report.items_processed, 200)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(report.p99_ms, report.p50_ms)
        self.assertGreater(report.peak_memory_bytes, 0)

    def test_fuzz_harness_aggregates_pass_fail_and_quarantine_counts(self) -> None:
        harness = FuzzHarness()

        def ok_probe(rng: random.Random) -> tuple[bool, int, list[str], list[str]]:
            return (rng.random() >= 0.0, 2, ["CODE_A"], [])

        def fail_probe(_rng: random.Random) -> tuple[bool, int, list[str], list[str]]:
            return (False, 1, ["CODE_B"], ["synthetic failure"])

        report = harness.run(probes={"good": ok_probe, "bad": fail_probe}, seed=11, trials_per_probe=3)
        self.assertEqual(report.total_cases, 6)
        self.assertEqual(report.passed_cases, 3)
        self.assertEqual(report.failed_cases, 3)
        self.assertEqual(report.quarantine_events, 9)
        self.assertEqual(report.error_codes_observed, ("CODE_A", "CODE_B"))
        self.assertTrue(report.invariants_verified["good"])
        self.assertFalse(report.invariants_verified["bad"])


if __name__ == "__main__":
    unittest.main()
