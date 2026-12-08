"""Tests for activation-epoch consistency, rollback warmup gating, and archive isolation.

Covers the operational requirements:

1. Health queries return a trustworthy, evidence-gated maintenance tier across
   baseline activations (publish and rollback).
2. Pre-overhaul alerts stay archive-only after a rollback even when the baseline
   version returns; they can be queried but never drive the active tier.
3. Under concurrent reporting and version changes, one query's baseline, scores,
   and persisted snapshots all belong to the same activation.
4. The system itself judges which post-activation readings can support a tier,
   instead of reusing stale post-overhaul scores that could miss real defects.
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from turbine_gear_health.accel_feed import RawAccelFrame
from turbine_gear_health.maint_decider import MaintenanceTier
from turbine_gear_health.runtime import GearboxMonitoringRuntime, default_baseline_for_turbine
from turbine_gear_health.server import create_server
from turbine_gear_health.turbine_vault import GearboxBaseline


def _frame(turbine_id: str, seq: int, value: float = 3.2, wind: float = 9.8, rpm: float = 14.0,
           unit: str = "m/s^2", status: str = "OK", t0: int = 1733600000000) -> RawAccelFrame:
    return RawAccelFrame(turbine_id, seq, t0 + seq * 1000, value, unit, wind, rpm, status)


class TestActivationConsistencyAndRollback(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.rt = GearboxMonitoringRuntime(data_dir=self._tmp.name)

    def tearDown(self) -> None:
        self.rt.close()
        self._tmp.cleanup()

    def test_query_baseline_scores_and_snapshots_share_one_activation(self) -> None:
        turbine_id = "WTG-ACT-1"
        self.rt.publish_baseline(default_baseline_for_turbine(turbine_id), expected_revision=None)
        self.rt.ingest_vibrations(
            turbine_id,
            [_frame(turbine_id, i) for i in range(1, 9)],
            idempotency_prefix="batch-a1",
        )
        view = self.rt.get_turbine_health(turbine_id)
        act = view["active_baseline"]["activation_id"]
        self.assertEqual(act, 1)
        self.assertEqual(view["latest_decision"]["activation_id"], act)
        self.assertEqual(view["readiness"]["activation_id"], act)
        self.assertTrue(view["active_snapshots"])
        for snap in view["active_snapshots"]:
            self.assertEqual(snap["activation_id"], act)

    def test_rollback_keeps_pre_overhaul_alerts_archive_only(self) -> None:
        turbine_id = "WTG-ACT-2"
        b1 = self.rt.publish_baseline(
            default_baseline_for_turbine(turbine_id), expected_revision=None
        )
        # Pre-overhaul warning under v1.
        self.rt.ingest_vibrations(
            turbine_id,
            [_frame(turbine_id, i, value=6.5) for i in range(1, 9)],
            idempotency_prefix="pre-overhaul",
        )
        pre_view = self.rt.get_turbine_health(turbine_id)
        self.assertTrue(pre_view["active_snapshots"])
        pre_overhaul_ids = {s["snapshot_id"] for s in pre_view["active_snapshots"]}

        # Overhaul: publish v2.
        b2 = GearboxBaseline(
            turbine_id=turbine_id,
            baseline_id="BL-OVERHAUL",
            version=2,
            revision=2,
            calibration_slope=b1.calibration_slope,
            calibration_intercept=b1.calibration_intercept,
            calibration_temperature=b1.calibration_temperature,
            ood_z_threshold=b1.ood_z_threshold,
            regimes=b1.regimes,
            notes="post-overhaul",
        )
        self.rt.publish_baseline(b2, expected_revision=1)
        self.rt.ingest_vibrations(
            turbine_id,
            [_frame(turbine_id, 100 + i) for i in range(1, 5)],
            idempotency_prefix="post-overhaul",
        )

        # Rollback to v1 — a new activation (revision 3), not a resurrection.
        rb = self.rt.rollback_baseline(turbine_id, target_version=1, expected_revision=2)
        self.assertEqual(rb.version, 1)
        self.assertEqual(rb.revision, 3)

        view = self.rt.get_turbine_health(turbine_id)
        self.assertEqual(view["active_baseline"]["version"], 1)
        self.assertEqual(view["active_baseline"]["activation_id"], 3)
        # No pre-overhaul snapshot may appear in the active view...
        active_ids = {s["snapshot_id"] for s in view["active_snapshots"]}
        self.assertTrue(pre_overhaul_ids.isdisjoint(active_ids))
        # ...but every older generation remains queryable in the archive.
        archived_ids = {s["snapshot_id"] for s in view["archived_snapshots"]}
        self.assertTrue(pre_overhaul_ids.issubset(archived_ids))
        self.assertTrue(all(s["is_superseded"] for s in view["archived_snapshots"]))

    def test_rollback_warmup_flags_insufficient_evidence_and_caps_tier(self) -> None:
        turbine_id = "WTG-ACT-3"
        b1 = self.rt.publish_baseline(
            default_baseline_for_turbine(turbine_id), expected_revision=None
        )
        # Build enough history under v1 to reach a high tier before overhaul.
        self.rt.ingest_vibrations(
            turbine_id,
            [_frame(turbine_id, i, value=7.0) for i in range(1, 12)],
            idempotency_prefix="v1-history",
        )
        b2 = GearboxBaseline(
            turbine_id=turbine_id,
            baseline_id="BL-OH",
            version=2,
            revision=2,
            calibration_slope=b1.calibration_slope,
            calibration_intercept=b1.calibration_intercept,
            calibration_temperature=b1.calibration_temperature,
            ood_z_threshold=b1.ood_z_threshold,
            regimes=b1.regimes,
        )
        self.rt.publish_baseline(b2, expected_revision=1)
        # A few calm post-overhaul frames would otherwise hide a fault after rollback.
        self.rt.ingest_vibrations(
            turbine_id,
            [_frame(turbine_id, 50 + i, value=3.1) for i in range(1, 4)],
            idempotency_prefix="v2-calm",
        )
        self.rt.rollback_baseline(turbine_id, target_version=1, expected_revision=2)

        # Immediately after rollback the vibration window is empty: no trustworthy tier yet.
        fresh_view = self.rt.get_turbine_health(turbine_id)
        self.assertFalse(fresh_view["readiness"]["evidence_ready"])
        self.assertIn("ACTIVATION_WARMUP", fresh_view["readiness"]["warmup_reasons"])
        self.assertEqual(fresh_view["readiness"]["samples_since_activation"], 0)

        # A couple of severe readings arrive before the window fills: duty engineers get
        # a conservative directive (never EMERGENCY_STOP on thin evidence, never NORMAL
        # by blindly reusing post-overhaul calm scores).
        summary = self.rt.ingest_vibrations(
            turbine_id,
            [_frame(turbine_id, 80 + i, value=8.0) for i in range(1, 3)],
            idempotency_prefix="rb-early",
        )
        decision = summary["latest_decision"]
        self.assertFalse(decision["evidence_ready"])
        self.assertNotEqual(decision["tier"], MaintenanceTier.EMERGENCY_STOP.value)
        self.assertNotEqual(decision["tier"], MaintenanceTier.NORMAL.value)
        self.assertEqual(decision["activation_id"], 3)

        # Once enough fresh readings accumulate, readiness flips and the tier is confirmed.
        self.rt.ingest_vibrations(
            turbine_id,
            [_frame(turbine_id, 90 + i, value=8.0) for i in range(1, 8)],
            idempotency_prefix="rb-filled",
        )
        ready_view = self.rt.get_turbine_health(turbine_id)
        self.assertTrue(ready_view["readiness"]["evidence_ready"])
        self.assertGreaterEqual(
            ready_view["latest_decision"]["samples_since_activation"], 6
        )

    def test_concurrent_publish_cannot_split_a_query_across_activations(self) -> None:
        turbine_id = "WTG-ACT-4"
        b1 = self.rt.publish_baseline(
            default_baseline_for_turbine(turbine_id), expected_revision=None
        )
        self.rt.ingest_vibrations(
            turbine_id,
            [_frame(turbine_id, i) for i in range(1, 10)],
            idempotency_prefix="seed",
        )
        stop = threading.Event()
        violations: list[str] = []

        def publisher() -> None:
            rev = 1
            version = 2
            while not stop.is_set():
                try:
                    nxt = GearboxBaseline(
                        turbine_id=turbine_id,
                        baseline_id=f"BL-CONC-{version}",
                        version=version,
                        revision=rev + 1,
                        calibration_slope=b1.calibration_slope,
                        calibration_intercept=b1.calibration_intercept,
                        calibration_temperature=b1.calibration_temperature,
                        ood_z_threshold=b1.ood_z_threshold,
                        regimes=b1.regimes,
                    )
                    saved = self.rt.publish_baseline(nxt, expected_revision=rev)
                    rev = saved.revision
                    version += 1
                except Exception:
                    # Revision conflicts under contention are expected and safe.
                    pass

        def reporter() -> None:
            seq = 1000
            while not stop.is_set():
                try:
                    summary = self.rt.ingest_vibrations(
                        turbine_id,
                        [_frame(turbine_id, seq + k) for k in range(3)],
                        idempotency_prefix=f"conc-{seq}",
                    )
                    act = summary["activation_id"]
                    for ev in summary["evaluations"]:
                        if ev["activation_id"] != act:
                            violations.append(
                                f"evaluation activation {ev['activation_id']} != batch {act}"
                            )
                    seq += 3
                except Exception as exc:  # pragma: no cover - diagnostic only
                    violations.append(f"reporter error: {exc!r}")

        def reader() -> None:
            while not stop.is_set():
                view = self.rt.get_turbine_health(turbine_id)
                act = view["active_baseline"]["activation_id"]
                if view["latest_decision"] is not None:
                    if view["latest_decision"]["activation_id"] != act:
                        violations.append("decision activation differs from active baseline")
                if view["readiness"]["activation_id"] != act:
                    violations.append("readiness activation differs from active baseline")
                for snap in view["active_snapshots"]:
                    if snap["activation_id"] != act:
                        violations.append("snapshot activation differs from active baseline")

        threads = [
            threading.Thread(target=publisher, daemon=True),
            threading.Thread(target=reporter, daemon=True),
            threading.Thread(target=reader, daemon=True),
        ]
        for t in threads:
            t.start()
        stop.wait(2.0)
        stop.set()
        for t in threads:
            t.join(timeout=5)
        self.assertEqual(violations, [])


class TestHttpActivationSemantics(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.httpd = create_server(host="127.0.0.1", port=0, data_dir=self._tmp.name)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.runtime.close()
        self._tmp.cleanup()

    def _json(self, url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_health_payload_carries_activation_and_readiness(self) -> None:
        base = f"http://127.0.0.1:{self.port}"
        turbine = "WTG-HTTP-ACT"
        frames = [
            {
                "seq": i,
                "ts_ms": 1733600000000 + i * 1000,
                "value": 3.2,
                "unit": "m/s^2",
                "wind_mps": 9.8,
                "rpm": 14.0,
                "status": "OK",
            }
            for i in range(1, 5)
        ]
        st, _ = self._json(
            f"{base}/api/v1/turbines/{turbine}/vibrations",
            method="POST",
            payload={"frames": frames, "idempotency_key": "http-seed"},
        )
        self.assertEqual(st, 200)
        st_h, health = self._json(f"{base}/api/v1/turbines/{turbine}/health")
        self.assertEqual(st_h, 200)
        self.assertIn("activation_id", health["active_baseline"])
        self.assertIn("readiness", health)
        self.assertIn("evidence_ready", health["readiness"])
        self.assertIn("archived_snapshots", health)
        st_s, shifts = self._json(f"{base}/api/v1/turbines/{turbine}/shifts")
        self.assertEqual(st_s, 200)
        self.assertEqual(shifts["activation_id"], health["active_baseline"]["activation_id"])


if __name__ == "__main__":
    unittest.main()
