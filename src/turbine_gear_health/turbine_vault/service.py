"""SQLite WAL baseline store, optimistic revision lock, rollback audit, and harnesses."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sqlite3
import threading
import time
import tracemalloc
from typing import Any, Callable

from .contracts import (
    AuditRecord,
    BenchReport,
    FuzzReport,
    GearboxBaseline,
    InspectionSnapshot,
    RegimeBaselineProfile,
    VaultError,
    VaultErrorCode,
)


class TurbineVaultStore:
    """Thread-safe SQLite WAL repository for versioned gearbox baselines and snapshots."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_and_migrate()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _configure_and_migrate(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS turbine_heads (
                    turbine_id TEXT PRIMARY KEY,
                    active_version INTEGER NOT NULL,
                    revision INTEGER NOT NULL,
                    active_activation_id INTEGER NOT NULL DEFAULT 0,
                    updated_at_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS gearbox_baselines (
                    turbine_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    baseline_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    calibration_slope REAL NOT NULL,
                    calibration_intercept REAL NOT NULL,
                    calibration_temperature REAL NOT NULL,
                    ood_z_threshold REAL NOT NULL,
                    regimes_json TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (turbine_id, version)
                );

                CREATE TABLE IF NOT EXISTS inspection_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    turbine_id TEXT NOT NULL,
                    baseline_version INTEGER NOT NULL,
                    idempotency_key TEXT,
                    ts_ms INTEGER NOT NULL,
                    regime TEXT NOT NULL,
                    health_score REAL NOT NULL,
                    failure_risk REAL NOT NULL,
                    maint_tier TEXT NOT NULL,
                    shift_level TEXT NOT NULL,
                    ood_flag INTEGER NOT NULL,
                    is_superseded INTEGER NOT NULL DEFAULT 0,
                    activation_id INTEGER,
                    details_json TEXT NOT NULL
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_snapshots_idempotency
                    ON inspection_snapshots(turbine_id, idempotency_key)
                    WHERE idempotency_key IS NOT NULL;

                CREATE INDEX IF NOT EXISTS idx_snapshots_turbine_ts
                    ON inspection_snapshots(turbine_id, is_superseded, ts_ms DESC);

                CREATE TABLE IF NOT EXISTS baseline_audit_log (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    turbine_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    from_version INTEGER,
                    to_version INTEGER NOT NULL,
                    revision INTEGER NOT NULL,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    ts_ms INTEGER NOT NULL
                );
                """
            )
            # Lightweight additive migration for databases created before activation tracking.
            head_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(turbine_heads);")}
            if "active_activation_id" not in head_cols:
                self._conn.execute(
                    "ALTER TABLE turbine_heads ADD COLUMN active_activation_id INTEGER NOT NULL DEFAULT 0;"
                )
            snap_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(inspection_snapshots);")}
            if "activation_id" not in snap_cols:
                self._conn.execute("ALTER TABLE inspection_snapshots ADD COLUMN activation_id INTEGER;")
                # Legacy snapshots predate activation tracking: assign them to generation 0
                # so they remain archive-only and never resurrect into a later active view.
                self._conn.execute(
                    "UPDATE inspection_snapshots SET activation_id = 0 WHERE activation_id IS NULL;"
                )
                self._conn.execute(
                    "UPDATE inspection_snapshots SET is_superseded = 1 WHERE activation_id = 0;"
                )
            # Safe for both fresh and migrated databases once the column exists.
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_snapshots_activation "
                "ON inspection_snapshots(turbine_id, activation_id);"
            )
            # Legacy rows with zero/NULL activation are treated as archived generations.
            self._conn.execute(
                "UPDATE turbine_heads SET active_activation_id = revision WHERE active_activation_id = 0;"
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_baseline(self, row: sqlite3.Row) -> GearboxBaseline:
        raw_regimes = json.loads(row["regimes_json"])
        regimes = {
            name: RegimeBaselineProfile.from_dict(name, cfg)
            for name, cfg in raw_regimes.items()
        }
        return GearboxBaseline(
            turbine_id=row["turbine_id"],
            baseline_id=row["baseline_id"],
            version=int(row["version"]),
            revision=int(row["revision"]),
            calibration_slope=float(row["calibration_slope"]),
            calibration_intercept=float(row["calibration_intercept"]),
            calibration_temperature=float(row["calibration_temperature"]),
            ood_z_threshold=float(row["ood_z_threshold"]),
            regimes=regimes,
            notes=row["notes"],
            created_at_ms=int(row["created_at_ms"]),
            is_active=bool(row["is_active"]),
        )

    def _row_to_snapshot(self, row: sqlite3.Row) -> InspectionSnapshot:
        keys = row.keys()
        activation_value = row["activation_id"] if "activation_id" in keys else None
        return InspectionSnapshot(
            snapshot_id=row["snapshot_id"],
            turbine_id=row["turbine_id"],
            baseline_version=int(row["baseline_version"]),
            idempotency_key=row["idempotency_key"],
            ts_ms=int(row["ts_ms"]),
            regime=row["regime"],
            health_score=float(row["health_score"]),
            failure_risk=float(row["failure_risk"]),
            maint_tier=row["maint_tier"],
            shift_level=row["shift_level"],
            ood_flag=bool(row["ood_flag"]),
            is_superseded=bool(row["is_superseded"]),
            details=json.loads(row["details_json"]),
            activation_id=None if activation_value is None else int(activation_value),
        )

    def publish_baseline(
        self,
        baseline: GearboxBaseline,
        expected_revision: int | None = None,
        actor: str = "operator",
        reason: str = "publish",
    ) -> GearboxBaseline:
        """Atomically publish a new baseline version with optimistic revision locking."""
        now_ms = baseline.created_at_ms or int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                head = self._conn.execute(
                    "SELECT active_version, revision FROM turbine_heads WHERE turbine_id = ?",
                    (baseline.turbine_id,),
                ).fetchone()
                if head is None:
                    if expected_revision not in (None, 0):
                        raise VaultError(
                            VaultErrorCode.REVISION_CONFLICT,
                            f"Turbine {baseline.turbine_id} has no baseline yet; expected_revision={expected_revision}",
                        )
                    prev_version: int | None = None
                    next_version = 1
                    next_revision = 1
                else:
                    current_rev = int(head["revision"])
                    prev_version = int(head["active_version"])
                    if expected_revision is None or expected_revision != current_rev:
                        raise VaultError(
                            VaultErrorCode.REVISION_CONFLICT,
                            f"Revision mismatch for {baseline.turbine_id}: expected={expected_revision}, current={current_rev}",
                        )
                    max_ver_row = self._conn.execute(
                        "SELECT MAX(version) AS mv FROM gearbox_baselines WHERE turbine_id = ?",
                        (baseline.turbine_id,),
                    ).fetchone()
                    next_version = int(max_ver_row["mv"]) + 1
                    next_revision = current_rev + 1

                self._conn.execute(
                    "UPDATE gearbox_baselines SET is_active = 0 WHERE turbine_id = ?",
                    (baseline.turbine_id,),
                )
                regimes_json = json.dumps(
                    {k: v.to_dict() for k, v in baseline.regimes.items()},
                    sort_keys=True,
                )
                self._conn.execute(
                    """
                    INSERT INTO gearbox_baselines (
                        turbine_id, version, baseline_id, revision,
                        calibration_slope, calibration_intercept, calibration_temperature,
                        ood_z_threshold, regimes_json, notes, created_at_ms, is_active
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        baseline.turbine_id,
                        next_version,
                        baseline.baseline_id,
                        next_revision,
                        baseline.calibration_slope,
                        baseline.calibration_intercept,
                        baseline.calibration_temperature,
                        baseline.ood_z_threshold,
                        regimes_json,
                        baseline.notes,
                        now_ms,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO turbine_heads (
                        turbine_id, active_version, revision, active_activation_id, updated_at_ms
                    )
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(turbine_id) DO UPDATE SET
                        active_version = excluded.active_version,
                        revision = excluded.revision,
                        active_activation_id = excluded.active_activation_id,
                        updated_at_ms = excluded.updated_at_ms
                    """,
                    (baseline.turbine_id, next_version, next_revision, next_revision, now_ms),
                )
                # Every earlier activation is now superseded. Pre-overhaul alerts stay
                # archived forever: activation identity, not version equality, gates the
                # active view, so a later rollback can never resurrect them.
                self._conn.execute(
                    """
                    UPDATE inspection_snapshots
                    SET is_superseded = 1
                    WHERE turbine_id = ? AND COALESCE(activation_id, 0) != ?
                    """,
                    (baseline.turbine_id, next_revision),
                )
                self._conn.execute(
                    """
                    INSERT INTO baseline_audit_log (
                        turbine_id, action, from_version, to_version, revision, actor, reason, ts_ms
                    ) VALUES (?, 'PUBLISH', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        baseline.turbine_id,
                        prev_version,
                        next_version,
                        next_revision,
                        actor,
                        reason,
                        now_ms,
                    ),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

        return self.get_active_baseline(baseline.turbine_id)

    def rollback_baseline(
        self,
        turbine_id: str,
        target_version: int,
        expected_revision: int,
        actor: str = "operator",
        reason: str = "rollback",
    ) -> GearboxBaseline:
        """Roll back a turbine to an earlier persisted baseline version atomically."""
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                head = self._conn.execute(
                    "SELECT active_version, revision FROM turbine_heads WHERE turbine_id = ?",
                    (turbine_id,),
                ).fetchone()
                if head is None:
                    raise VaultError(
                        VaultErrorCode.BASELINE_NOT_FOUND,
                        f"No baseline found for turbine {turbine_id}",
                    )
                current_rev = int(head["revision"])
                from_version = int(head["active_version"])
                if expected_revision != current_rev:
                    raise VaultError(
                        VaultErrorCode.REVISION_CONFLICT,
                        f"Rollback revision conflict: expected={expected_revision}, current={current_rev}",
                    )
                target_row = self._conn.execute(
                    "SELECT version FROM gearbox_baselines WHERE turbine_id = ? AND version = ?",
                    (turbine_id, target_version),
                ).fetchone()
                if target_row is None:
                    raise VaultError(
                        VaultErrorCode.ROLLBACK_TARGET_NOT_FOUND,
                        f"Baseline version {target_version} does not exist for {turbine_id}",
                    )
                next_revision = current_rev + 1
                self._conn.execute(
                    "UPDATE gearbox_baselines SET is_active = 0 WHERE turbine_id = ?",
                    (turbine_id,),
                )
                self._conn.execute(
                    """
                    UPDATE gearbox_baselines
                    SET is_active = 1, revision = ?
                    WHERE turbine_id = ? AND version = ?
                    """,
                    (next_revision, turbine_id, target_version),
                )
                self._conn.execute(
                    """
                    UPDATE turbine_heads
                    SET active_version = ?, revision = ?, active_activation_id = ?, updated_at_ms = ?
                    WHERE turbine_id = ?
                    """,
                    (target_version, next_revision, next_revision, now_ms, turbine_id),
                )
                # A rollback starts a *new* activation even though the baseline version
                # matches an earlier generation. Snapshots from prior activations stay
                # archived: pre-overhaul alerts are queryable via audit/archive views only
                # and never re-enter the active maintenance picture.
                self._conn.execute(
                    """
                    UPDATE inspection_snapshots
                    SET is_superseded = 1
                    WHERE turbine_id = ? AND COALESCE(activation_id, 0) != ?
                    """,
                    (turbine_id, next_revision),
                )
                self._conn.execute(
                    """
                    INSERT INTO baseline_audit_log (
                        turbine_id, action, from_version, to_version, revision, actor, reason, ts_ms
                    ) VALUES (?, 'ROLLBACK', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        turbine_id,
                        from_version,
                        target_version,
                        next_revision,
                        actor,
                        reason,
                        now_ms,
                    ),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

        return self.get_active_baseline(turbine_id)

    def get_active_baseline(self, turbine_id: str) -> GearboxBaseline:
        """Fetch the active baseline for a turbine or raise BASELINE_NOT_FOUND."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT b.*
                FROM gearbox_baselines b
                JOIN turbine_heads h
                  ON h.turbine_id = b.turbine_id AND h.active_version = b.version
                WHERE b.turbine_id = ?
                """,
                (turbine_id,),
            ).fetchone()
            if row is None:
                raise VaultError(
                    VaultErrorCode.BASELINE_NOT_FOUND,
                    f"No active baseline for turbine {turbine_id}",
                )
            return self._row_to_baseline(row)

    def list_baseline_versions(self, turbine_id: str) -> list[GearboxBaseline]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM gearbox_baselines WHERE turbine_id = ? ORDER BY version ASC",
                (turbine_id,),
            ).fetchall()
            return [self._row_to_baseline(r) for r in rows]

    def record_snapshot(
        self, snapshot: InspectionSnapshot
    ) -> tuple[InspectionSnapshot, bool]:
        """Persist an inspection snapshot idempotently, isolating stale baseline versions."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                if snapshot.idempotency_key is not None:
                    existing = self._conn.execute(
                        """
                        SELECT * FROM inspection_snapshots
                        WHERE turbine_id = ? AND idempotency_key = ?
                        """,
                        (snapshot.turbine_id, snapshot.idempotency_key),
                    ).fetchone()
                    if existing is not None:
                        self._conn.execute("COMMIT;")
                        return self._row_to_snapshot(existing), False

                head = self._conn.execute(
                    "SELECT active_version, active_activation_id FROM turbine_heads WHERE turbine_id = ?",
                    (snapshot.turbine_id,),
                ).fetchone()
                if head is not None:
                    active_version = int(head["active_version"])
                    current_activation = int(head["active_activation_id"])
                else:
                    active_version = snapshot.baseline_version
                    current_activation = snapshot.activation_id or 0
                # The caller may pin an explicit activation (e.g. epoch captured before
                # processing a batch); otherwise bind to the currently active activation.
                activation_id = (
                    snapshot.activation_id
                    if snapshot.activation_id is not None
                    else current_activation
                )
                superseded = snapshot.is_superseded or (
                    snapshot.baseline_version != active_version
                    or activation_id != current_activation
                )

                self._conn.execute(
                    """
                    INSERT INTO inspection_snapshots (
                        snapshot_id, turbine_id, baseline_version, idempotency_key,
                        ts_ms, regime, health_score, failure_risk, maint_tier,
                        shift_level, ood_flag, is_superseded, activation_id, details_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot.snapshot_id,
                        snapshot.turbine_id,
                        snapshot.baseline_version,
                        snapshot.idempotency_key,
                        snapshot.ts_ms,
                        snapshot.regime,
                        snapshot.health_score,
                        snapshot.failure_risk,
                        snapshot.maint_tier,
                        snapshot.shift_level,
                        1 if snapshot.ood_flag else 0,
                        1 if superseded else 0,
                        activation_id,
                        json.dumps(snapshot.details, sort_keys=True),
                    ),
                )
                row = self._conn.execute(
                    "SELECT * FROM inspection_snapshots WHERE snapshot_id = ?",
                    (snapshot.snapshot_id,),
                ).fetchone()
                self._conn.execute("COMMIT;")
                return self._row_to_snapshot(row), True
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def query_snapshots(
        self, turbine_id: str, active_only: bool = True, limit: int = 50
    ) -> list[InspectionSnapshot]:
        """Query snapshots.

        ``active_only=True`` returns only snapshots produced under the turbine's
        current activation (matching ``turbine_heads.active_activation_id``).
        Snapshots from earlier overhauls remain archived even if a rollback restores
        the same baseline version, so pre-overhaul alerts can never drive current
        maintenance decisions. Use ``active_only=False`` for the full audit archive.
        """
        with self._lock:
            if active_only:
                rows = self._conn.execute(
                    """
                    SELECT s.*
                    FROM inspection_snapshots s
                    JOIN turbine_heads h
                      ON h.turbine_id = s.turbine_id
                     AND COALESCE(s.activation_id, 0) = h.active_activation_id
                    WHERE s.turbine_id = ? AND s.is_superseded = 0
                    ORDER BY s.ts_ms DESC
                    LIMIT ?
                    """,
                    (turbine_id, max(1, limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM inspection_snapshots
                    WHERE turbine_id = ?
                    ORDER BY ts_ms DESC
                    LIMIT ?
                    """,
                    (turbine_id, max(1, limit)),
                ).fetchall()
            return [self._row_to_snapshot(r) for r in rows]

    def get_active_activation_id(self, turbine_id: str) -> int:
        """Return the monotonic activation id (revision at activation time) for a turbine."""
        with self._lock:
            row = self._conn.execute(
                "SELECT active_activation_id FROM turbine_heads WHERE turbine_id = ?",
                (turbine_id,),
            ).fetchone()
            if row is None:
                raise VaultError(
                    VaultErrorCode.BASELINE_NOT_FOUND,
                    f"No active baseline for turbine {turbine_id}",
                )
            return int(row["active_activation_id"])

    def get_audit_log(self, turbine_id: str, limit: int = 50) -> list[AuditRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM baseline_audit_log
                WHERE turbine_id = ?
                ORDER BY audit_id DESC
                LIMIT ?
                """,
                (turbine_id, max(1, limit)),
            ).fetchall()
            return [
                AuditRecord(
                    audit_id=int(r["audit_id"]),
                    turbine_id=r["turbine_id"],
                    action=r["action"],
                    from_version=None if r["from_version"] is None else int(r["from_version"]),
                    to_version=int(r["to_version"]),
                    revision=int(r["revision"]),
                    actor=r["actor"],
                    reason=r["reason"],
                    ts_ms=int(r["ts_ms"]),
                )
                for r in rows
            ]

    def health_check(self) -> dict[str, Any]:
        with self._lock:
            mode = self._conn.execute("PRAGMA journal_mode;").fetchone()[0]
            turbines = self._conn.execute("SELECT COUNT(*) FROM turbine_heads;").fetchone()[0]
            snapshots = self._conn.execute("SELECT COUNT(*) FROM inspection_snapshots;").fetchone()[0]
            archived = self._conn.execute(
                "SELECT COUNT(*) FROM inspection_snapshots WHERE is_superseded = 1;"
            ).fetchone()[0]
            return {
                "status": "ok",
                "journal_mode": str(mode),
                "turbines_registered": int(turbines),
                "snapshots_stored": int(snapshots),
                "snapshots_archived": int(archived),
            }


class BenchmarkHarness:
    """Measures throughput, latency percentiles, and tracemalloc peak memory."""

    @staticmethod
    def _percentile(sorted_values: list[float], q: float) -> float:
        if not sorted_values:
            return 0.0
        idx = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
        return sorted_values[idx]

    def run(
        self,
        items: int,
        step_fn: Callable[[int], Any],
        warmup: int = 32,
    ) -> BenchReport:
        """Execute step_fn across items and report latency and memory metrics."""
        count = max(1, items)
        for i in range(max(0, warmup)):
            step_fn(i)

        latencies_ms: list[float] = []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        start_total = time.perf_counter()
        for idx in range(count):
            t0 = time.perf_counter()
            step_fn(idx + warmup)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed_ms = max(1e-6, (time.perf_counter() - start_total) * 1000.0)
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        latencies_ms.sort()
        throughput = count / (elapsed_ms / 1000.0)
        return BenchReport(
            items_processed=count,
            elapsed_ms=elapsed_ms,
            throughput_items_per_sec=throughput,
            p50_ms=self._percentile(latencies_ms, 0.50),
            p95_ms=self._percentile(latencies_ms, 0.95),
            p99_ms=self._percentile(latencies_ms, 0.99),
            peak_memory_bytes=int(peak_mem),
            current_memory_bytes=int(current_mem),
            memory_per_item_bytes=float(peak_mem) / float(count),
        )


class FuzzHarness:
    """Runs adversarial perturbation probes against injected verification callbacks."""

    def run(
        self,
        probes: dict[str, Callable[[random.Random], tuple[bool, int, list[str], list[str]]]],
        seed: int = 202611,
        trials_per_probe: int = 12,
    ) -> FuzzReport:
        """Execute randomized invariant probes and aggregate failure/quarantine counts."""
        rng = random.Random(seed)
        total = 0
        passed = 0
        failed = 0
        quarantine_total = 0
        error_codes: set[str] = set()
        invariants_verified: dict[str, bool] = {}
        failures: list[str] = []

        for probe_name, probe_fn in probes.items():
            probe_ok = True
            for trial in range(max(1, trials_per_probe)):
                total += 1
                ok, q_count, codes, msgs = probe_fn(rng)
                quarantine_total += q_count
                error_codes.update(codes)
                if ok:
                    passed += 1
                else:
                    failed += 1
                    probe_ok = False
                    for msg in msgs:
                        if len(failures) < 12:
                            failures.append(f"{probe_name}[{trial}]: {msg}")
            invariants_verified[probe_name] = probe_ok

        return FuzzReport(
            seed=seed,
            total_cases=total,
            passed_cases=passed,
            failed_cases=failed,
            quarantine_events=quarantine_total,
            error_codes_observed=tuple(sorted(error_codes)),
            invariants_verified=invariants_verified,
            sample_failures=tuple(failures),
        )
