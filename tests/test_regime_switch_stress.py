"""Long-stream version-switch stress test enforcing P95 latency and memory ceilings."""

from __future__ import annotations

import tempfile
import unittest

from turbine_gear_health.runtime import GearboxMonitoringRuntime


class TestRegimeSwitchStress(unittest.TestCase):
    def test_long_stream_switch_stays_under_p95_and_memory_limits(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            runtime = GearboxMonitoringRuntime(data_dir=data_dir)
            try:
                report = runtime.run_regime_switch_stress(
                    items=2400,
                    switch_every=200,
                    p95_limit_ms=3.0,
                    memory_limit_bytes=2 * 1024 * 1024,
                )
            finally:
                runtime.close()

            self.assertEqual(report["status"], "ok")
            # Repeated activations actually happened and exercised publish/rollback paths.
            self.assertGreaterEqual(report["activation_switches"], 10)
            self.assertGreaterEqual(report["distinct_versions"], 2)
            # Hard operational ceilings from the long-stream requirements.
            self.assertLessEqual(report["p95_ms"], 3.0)
            self.assertTrue(report["p95_within_limit"])
            self.assertLessEqual(report["peak_memory_bytes"], 2 * 1024 * 1024)
            self.assertTrue(report["memory_within_limit"])


if __name__ == "__main__":
    unittest.main()
