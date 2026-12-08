"""Command-line entry point for demo, bench, fuzz, and HTTP server workflows."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from turbine_gear_health.runtime import GearboxMonitoringRuntime
from turbine_gear_health.server import create_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turbine-gear-health",
        description="Wind-turbine gearbox vibration health monitor CLI",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Optional directory for SQLite WAL persistence (defaults to APP_DATA_DIR or temp dir)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end sample workflow and emit JSON summary")

    bench_p = sub.add_parser("bench", help="Run throughput, P95 latency, and memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Number of vibration frames to process")

    fuzz_p = sub.add_parser("fuzz", help="Run adversarial invariance and extreme-value fuzz probes")
    fuzz_p.add_argument("--seed", type=int, default=202611, help="Deterministic PRNG seed")
    fuzz_p.add_argument("--trials", type=int, default=12, help="Number of trials per invariant probe")

    serve_p = sub.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        httpd = create_server(host=args.host, port=args.port, data_dir=args.data_dir)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
            httpd.runtime.close()
        return 0

    runtime = GearboxMonitoringRuntime(data_dir=args.data_dir)
    try:
        if args.command == "demo":
            result = runtime.run_demo()
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
            return 0

        if args.command == "bench":
            report = runtime.run_bench(items=args.items)
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
            return 0

        if args.command == "fuzz":
            report = runtime.run_fuzz(seed=args.seed, trials_per_probe=args.trials)
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
            return 0 if report.failed_cases == 0 else 1
    finally:
        runtime.close()

    return 2


if __name__ == "__main__":
    sys.exit(main())
