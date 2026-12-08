"""End-to-end tests for runtime version propagation, CLI subcommands, and live HTTP server."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from turbine_gear_health.cli import main as cli_main
from turbine_gear_health.runtime import GearboxMonitoringRuntime, default_baseline_for_turbine
from turbine_gear_health.server import create_server


class TestCliAndHttpE2E(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _http_json(
        self,
        url: str,
        method: str = "GET",
        payload: dict | None = None,
    ) -> tuple[int, dict]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_cli_demo_returns_structured_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["--data-dir", self.data_dir, "demo"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["status"], "ok")
        self.assertEqual(parsed["post_overhaul_baseline"]["version"], 2)
        self.assertEqual(parsed["active_snapshot_count_after_upgrade"], 2)

    def test_cli_bench_measures_bounded_throughput_and_memory(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["--data-dir", self.data_dir, "bench", "--items", "400"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["items_processed"], 400)
        self.assertGreater(parsed["throughput_items_per_sec"], 100.0)
        self.assertGreater(parsed["peak_memory_bytes"], 0)

    def test_cli_fuzz_passes_all_invariants(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["--data-dir", self.data_dir, "fuzz", "--seed", "202611", "--trials", "6"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["failed_cases"], 0)
        self.assertGreater(parsed["quarantine_events"], 0)
        self.assertTrue(all(parsed["invariants_verified"].values()))

    def test_http_healthz_and_routes_endpoints(self) -> None:
        httpd = create_server(host="127.0.0.1", port=0, data_dir=self.data_dir)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            st_h, body_h = self._http_json(f"http://127.0.0.1:{port}/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(body_h["status"], "ok")
            self.assertEqual(body_h["vault"]["journal_mode"].lower(), "wal")

            st_r, body_r = self._http_json(f"http://127.0.0.1:{port}/routes")
            self.assertEqual(st_r, 200)
            paths = {r["path"] for r in body_r["routes"]}
            self.assertIn("/api/v1/turbines/<id>/vibrations", paths)
            self.assertIn("/api/v1/turbines/<id>/health", paths)
            self.assertIn("/api/v1/turbines/<id>/shifts", paths)
            self.assertIn("/api/v1/baselines", paths)
        finally:
            httpd.shutdown()
            httpd.server_close()
            httpd.runtime.close()

    def test_http_full_vibration_ingest_health_and_shifts_flow(self) -> None:
        httpd = create_server(host="127.0.0.1", port=0, data_dir=self.data_dir)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            frames = [
                {"seq": i, "ts_ms": 1733600000000 + i * 1000, "value": 0.33 if i % 2 else 3.25, "unit": "g" if i % 2 else "m/s^2", "wind_mps": 9.8, "rpm": 14.0, "status": "OK"}
                for i in range(1, 18)
            ]
            # Inject one extreme EMI spike that must be suppressed.
            frames.append(
                {"seq": 18, "ts_ms": 1733600018000, "value": 72.0, "unit": "m/s^2", "wind_mps": 9.9, "rpm": 14.1, "status": "OK"}
            )
            st_post, post_body = self._http_json(
                f"{base}/api/v1/turbines/WTG-HTTP-1/vibrations",
                method="POST",
                payload={"frames": frames, "idempotency_key": "batch-1"},
            )
            self.assertEqual(st_post, 200)
            self.assertEqual(post_body["evaluated_frames"], 18)
            self.assertTrue(post_body["evaluations"][-1]["was_suppressed"])
            self.assertNotEqual(post_body["latest_decision"]["tier"], "EMERGENCY_STOP")

            st_health, health_body = self._http_json(f"{base}/api/v1/turbines/WTG-HTTP-1/health")
            self.assertEqual(st_health, 200)
            self.assertEqual(health_body["active_baseline"]["version"], 1)
            self.assertGreaterEqual(len(health_body["active_snapshots"]), 10)

            st_shifts, shifts_body = self._http_json(f"{base}/api/v1/turbines/WTG-HTTP-1/shifts")
            self.assertEqual(st_shifts, 200)
            self.assertEqual(shifts_body["baseline_version"], 1)
            self.assertGreaterEqual(len(shifts_body["shifts"]), 3)
        finally:
            httpd.shutdown()
            httpd.server_close()
            httpd.runtime.close()

    def test_http_baselines_publish_conflict_and_rollback(self) -> None:
        httpd = create_server(host="127.0.0.1", port=0, data_dir=self.data_dir)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            bl = default_baseline_for_turbine("WTG-HTTP-BL").to_dict()
            st_c, created = self._http_json(
                f"{base}/api/v1/baselines",
                method="POST",
                payload={"action": "publish", "baseline": bl},
            )
            self.assertEqual(st_c, 201)
            self.assertEqual(created["baseline"]["revision"], 1)

            # Stale expected_revision triggers 409 REVISION_CONFLICT.
            st_err, err_body = self._http_json(
                f"{base}/api/v1/baselines",
                method="POST",
                payload={"action": "publish", "baseline": bl, "expected_revision": 99},
            )
            self.assertEqual(st_err, 409)
            self.assertEqual(err_body["error_code"], "REVISION_CONFLICT")

            # Publish v2, then roll back to v1.
            bl["baseline_id"] = "BL-HTTP-V2"
            st_v2, v2_body = self._http_json(
                f"{base}/api/v1/baselines",
                method="POST",
                payload={"action": "publish", "baseline": bl, "expected_revision": 1},
            )
            self.assertEqual(st_v2, 201)
            self.assertEqual(v2_body["baseline"]["version"], 2)

            st_rb, rb_body = self._http_json(
                f"{base}/api/v1/baselines",
                method="POST",
                payload={
                    "action": "rollback",
                    "turbine_id": "WTG-HTTP-BL",
                    "target_version": 1,
                    "expected_revision": 2,
                    "reason": "verify rollback",
                },
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(rb_body["baseline"]["version"], 1)
            self.assertEqual(rb_body["baseline"]["revision"], 3)
        finally:
            httpd.shutdown()
            httpd.server_close()
            httpd.runtime.close()

    def test_runtime_version_propagation_across_modules_and_rollback(self) -> None:
        rt = GearboxMonitoringRuntime(data_dir=self.data_dir)
        try:
            b1 = rt.publish_baseline(default_baseline_for_turbine("WTG-PROP"), expected_revision=None)
            self.assertEqual(b1.version, 1)
            # Publish v2 and verify all modules synchronize cleanly.
            b2_in = default_baseline_for_turbine("WTG-PROP", notes="v2 overhaul")
            b2 = rt.publish_baseline(b2_in, expected_revision=1)
            self.assertEqual(b2.version, 2)
            shifts = rt.get_turbine_shifts("WTG-PROP")
            self.assertEqual(shifts["baseline_version"], 2)
            rb = rt.rollback_baseline("WTG-PROP", target_version=1, expected_revision=2)
            self.assertEqual(rb.version, 1)
            self.assertEqual(rt.get_turbine_shifts("WTG-PROP")["baseline_version"], 1)
        finally:
            rt.close()


if __name__ == "__main__":
    unittest.main()
