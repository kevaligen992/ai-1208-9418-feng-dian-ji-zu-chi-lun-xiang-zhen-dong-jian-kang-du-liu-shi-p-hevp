"""End-to-end runtime coordinator wiring all eight gearbox health monitoring subsystems."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import threading
import time
from typing import Any

from turbine_gear_health.accel_feed import (
    AccelFeedProcessor,
    AccelUnit,
    ChannelState,
    FeedConfig,
    FeedError,
    NormalizedAccelFrame,
    RawAccelFrame,
)
from turbine_gear_health.band_scaler import (
    BandBoundaryConfig,
    OperatingRegime,
    RegimeBandScaler,
)
from turbine_gear_health.health_calibrator import (
    CalibratedHealth,
    HealthRiskCalibrator,
    safe_log_sigmoid,
    safe_sigmoid,
    safe_softmax,
)
from turbine_gear_health.impulse_trimmer import (
    ImpulseKind,
    StreamingImpulseTrimmer,
    TrimmerConfig,
)
from turbine_gear_health.maint_decider import (
    DeciderConfig,
    MaintenanceDecision,
    MaintenanceTier,
    MaintenanceTierArbiter,
)
from turbine_gear_health.regime_shift import (
    RegimeShiftAlert,
    RegimeShiftMonitor,
    ShiftConfig,
)
from turbine_gear_health.robust_moments import OnlineMomentAccumulator
from turbine_gear_health.turbine_vault import (
    BenchmarkHarness,
    BenchReport,
    FuzzHarness,
    FuzzReport,
    GearboxBaseline,
    InspectionSnapshot,
    RegimeBaselineProfile,
    TurbineVaultStore,
    VaultError,
    VaultErrorCode,
)


def default_data_dir() -> Path:
    """Resolve writable data directory outside the source tree."""
    env_dir = os.environ.get("APP_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "turbine_gear_health_data"


def default_baseline_for_turbine(turbine_id: str, notes: str = "Commissioning default") -> GearboxBaseline:
    """Create a standard 3-regime onshore wind-turbine gearbox baseline."""
    regimes = {
        OperatingRegime.LOW_WIND.value: RegimeBaselineProfile(
            regime=OperatingRegime.LOW_WIND.value,
            center_mps2=1.85,
            scale_mps2=0.42,
            reference_edges=(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
            reference_hist=(0.01, 0.03, 0.13, 0.33, 0.33, 0.13, 0.03, 0.01),
        ),
        OperatingRegime.RATED_WIND.value: RegimeBaselineProfile(
            regime=OperatingRegime.RATED_WIND.value,
            center_mps2=3.20,
            scale_mps2=0.68,
            reference_edges=(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
            reference_hist=(0.01, 0.03, 0.13, 0.33, 0.33, 0.13, 0.03, 0.01),
        ),
        OperatingRegime.HIGH_WIND.value: RegimeBaselineProfile(
            regime=OperatingRegime.HIGH_WIND.value,
            center_mps2=4.95,
            scale_mps2=0.95,
            reference_edges=(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
            reference_hist=(0.01, 0.03, 0.13, 0.33, 0.33, 0.13, 0.03, 0.01),
        ),
    }
    return GearboxBaseline(
        turbine_id=turbine_id,
        baseline_id=f"BL-{turbine_id}-V1",
        version=1,
        revision=1,
        calibration_slope=1.15,
        calibration_intercept=-2.4,
        calibration_temperature=1.0,
        ood_z_threshold=6.0,
        regimes=regimes,
        notes=notes,
        created_at_ms=int(time.time() * 1000),
    )


class _TurbinePipeline:
    """Per-turbine stateful streaming pipeline synchronized to an active baseline activation."""

    def __init__(self, baseline: GearboxBaseline) -> None:
        self.lock = threading.RLock()
        self.feed = AccelFeedProcessor(FeedConfig())
        self.scaler = RegimeBandScaler(baseline, BandBoundaryConfig())
        self.trimmers: dict[OperatingRegime, StreamingImpulseTrimmer] = {
            regime: StreamingImpulseTrimmer(TrimmerConfig()) for regime in OperatingRegime
        }
        self.calibrator = HealthRiskCalibrator(baseline)
        self.shift_monitor = RegimeShiftMonitor(baseline, ShiftConfig())
        self.decider = MaintenanceTierArbiter(baseline, DeciderConfig())
        self.latest_decision: MaintenanceDecision | None = None
        self.latest_health: CalibratedHealth | None = None
        self.latest_shift: RegimeShiftAlert | None = None

    @property
    def baseline(self) -> GearboxBaseline:
        """Baseline currently bound to every stateful subsystem."""
        return self.scaler.baseline

    @property
    def activation_id(self) -> int:
        """Activation epoch (revision) shared by scaler, calibrator, shift, and decider."""
        return self.decider.activation_id

    def sync_baseline(self, baseline: GearboxBaseline) -> bool:
        """Propagate baseline version update or rollback across all stateful subsystems."""
        with self.lock:
            changed_s = self.scaler.sync_baseline(baseline)
            changed_c = self.calibrator.sync_baseline(baseline)
            changed_r = self.shift_monitor.sync_baseline(baseline)
            changed_d = self.decider.sync_baseline(baseline)
            changed = changed_s or changed_c or changed_r or changed_d
            if changed:
                for trimmer in self.trimmers.values():
                    trimmer.reset()
                self.latest_decision = None
                self.latest_health = None
                self.latest_shift = None
            return changed

    def readiness_snapshot(self) -> dict[str, Any]:
        """System-assessed evidence readiness for the current activation's tier."""
        with self.lock:
            ready, reasons = self.decider.evidence_readiness(self.latest_shift)
            return {
                "activation_id": self.activation_id,
                "baseline_version": self.baseline.version,
                "evidence_ready": ready,
                "samples_since_activation": self.decider.samples_since_activation,
                "supporting_regime_count": self.decider.supporting_regime_count,
                "warmup_reasons": list(reasons),
                "regime_window_samples": {
                    regime.value: self.shift_monitor.evaluate_regime(regime.value).window_samples
                    for regime in OperatingRegime
                },
            }


class GearboxMonitoringRuntime:
    """Coordinates persistence, per-turbine pipelines, version propagation, bench, and fuzz."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        base_dir = Path(data_dir) if data_dir is not None else default_data_dir()
        base_dir.mkdir(parents=True, exist_ok=True)
        self._data_dir = base_dir
        self._vault = TurbineVaultStore(base_dir / "turbine_vault.sqlite3")
        self._pipelines: dict[str, _TurbinePipeline] = {}
        self._registry_lock = threading.RLock()

    @property
    def vault(self) -> TurbineVaultStore:
        return self._vault

    def close(self) -> None:
        self._vault.close()

    def _get_or_init_pipeline(self, turbine_id: str, auto_seed: bool = True) -> _TurbinePipeline:
        with self._registry_lock:
            try:
                active = self._vault.get_active_baseline(turbine_id)
            except VaultError as exc:
                if exc.code == VaultErrorCode.BASELINE_NOT_FOUND and auto_seed:
                    active = self._vault.publish_baseline(
                        default_baseline_for_turbine(turbine_id),
                        expected_revision=None,
                        actor="runtime-bootstrap",
                        reason="auto-seed default baseline",
                    )
                else:
                    raise
            pipe = self._pipelines.get(turbine_id)
            if pipe is None:
                pipe = _TurbinePipeline(active)
                self._pipelines[turbine_id] = pipe
            else:
                pipe.sync_baseline(active)
            return pipe

    def _locked_pipeline_snapshot(
        self, turbine_id: str
    ) -> tuple[_TurbinePipeline, GearboxBaseline, int]:
        """Return pipeline, bound baseline, and activation id under one consistent lock.

        All three describe the same activation. Callers keep the pipeline lock while
        consuming them so a concurrent publish/rollback cannot interleave a different
        baseline generation into a single query or batch.
        """
        pipe = self._get_or_init_pipeline(turbine_id, auto_seed=False)
        pipe.lock.acquire()
        try:
            # Re-sync inside the lock to pick up an activation that landed while waiting.
            active = self._vault.get_active_baseline(turbine_id)
            pipe.sync_baseline(active)
            return pipe, pipe.baseline, pipe.activation_id
        except BaseException:
            pipe.lock.release()
            raise

    def publish_baseline(
        self,
        baseline: GearboxBaseline,
        expected_revision: int | None = None,
        actor: str = "operator",
        reason: str = "publish",
    ) -> GearboxBaseline:
        """Persist a baseline version and immediately propagate to active in-memory subsystems."""
        saved = self._vault.publish_baseline(
            baseline,
            expected_revision=expected_revision,
            actor=actor,
            reason=reason,
        )
        with self._registry_lock:
            pipe = self._pipelines.get(saved.turbine_id)
            if pipe is None:
                self._pipelines[saved.turbine_id] = _TurbinePipeline(saved)
            else:
                pipe.sync_baseline(saved)
        return saved

    def rollback_baseline(
        self,
        turbine_id: str,
        target_version: int,
        expected_revision: int,
        actor: str = "operator",
        reason: str = "rollback",
    ) -> GearboxBaseline:
        """Roll back baseline in SQLite WAL and isolate stale state across all modules."""
        restored = self._vault.rollback_baseline(
            turbine_id=turbine_id,
            target_version=target_version,
            expected_revision=expected_revision,
            actor=actor,
            reason=reason,
        )
        with self._registry_lock:
            pipe = self._pipelines.get(turbine_id)
            if pipe is None:
                self._pipelines[turbine_id] = _TurbinePipeline(restored)
            else:
                pipe.sync_baseline(restored)
        return restored

    def _process_normalized_frame(
        self,
        pipe: _TurbinePipeline,
        frame: NormalizedAccelFrame,
        persist: bool,
        idempotency_prefix: str | None = None,
    ) -> dict[str, Any] | None:
        # Capture the activation epoch before any work so the whole evaluation —
        # scaled frame, health score, shift alert, decision, and persisted snapshot —
        # is provably bound to one activation even if a publish/rollback lands mid-batch.
        activation_id = pipe.activation_id
        scaled = pipe.scaler.scale_frame(frame)
        if scaled is None:
            return None

        trimmer = pipe.trimmers[scaled.regime]
        trimmed = trimmer.process(
            value=scaled.normalized_z,
            turbine_id=scaled.turbine_id,
            seq=scaled.seq,
            ts_ms=scaled.ts_ms,
            channel_state=scaled.channel_state,
        )
        health = pipe.calibrator.calibrate(scaled, trimmed)
        shift_alert = pipe.shift_monitor.observe(scaled, trimmed_z=trimmed.trimmed_value)
        decision = pipe.decider.decide(health, shift_alert)

        # Hard invariant: every artifact of this evaluation shares one activation.
        if not (
            scaled.baseline_version == health.baseline_version
            == shift_alert.baseline_version == decision.baseline_version
            == pipe.baseline.version
            and decision.activation_id == activation_id
        ):
            raise VaultError(
                VaultErrorCode.STORAGE_ERROR,
                "Internal activation epoch mismatch during frame evaluation",
            )

        pipe.latest_health = health
        pipe.latest_shift = shift_alert
        pipe.latest_decision = decision

        if persist:
            idem_key = (
                f"{idempotency_prefix}:{scaled.seq}"
                if idempotency_prefix
                else f"a{activation_id}:v{decision.baseline_version}:seq{scaled.seq}:ts{scaled.ts_ms}"
            )
            raw_id = f"{scaled.turbine_id}:{idem_key}:{activation_id}"
            snap_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:24]
            snapshot = InspectionSnapshot(
                snapshot_id=snap_id,
                turbine_id=scaled.turbine_id,
                baseline_version=decision.baseline_version,
                idempotency_key=idem_key,
                ts_ms=decision.ts_ms,
                regime=scaled.regime.value,
                health_score=decision.health_score,
                failure_risk=decision.failure_risk,
                maint_tier=decision.tier.value,
                shift_level=shift_alert.level.value,
                ood_flag=health.ood_flag,
                activation_id=activation_id,
                details={
                    "seq": scaled.seq,
                    "activation_id": activation_id,
                    "evidence_ready": decision.evidence_ready,
                    "samples_since_activation": decision.samples_since_activation,
                    "impulse_kind": trimmed.kind.value,
                    "was_suppressed": trimmed.is_suppressed,
                    "reason_codes": list(decision.reason_codes),
                    "curtailment_deferred": decision.curtailment_deferred,
                },
            )
            self._vault.record_snapshot(snapshot)

        return {
            "seq": scaled.seq,
            "ts_ms": scaled.ts_ms,
            "regime": scaled.regime.value,
            "baseline_version": decision.baseline_version,
            "activation_id": activation_id,
            "evidence_ready": decision.evidence_ready,
            "channel_state": scaled.channel_state,
            "impulse_kind": trimmed.kind.value,
            "was_suppressed": trimmed.is_suppressed,
            "health_score": round(decision.health_score, 4),
            "failure_risk": round(decision.failure_risk, 6),
            "ood_flag": health.ood_flag,
            "shift_level": shift_alert.level.value,
            "maint_tier": decision.tier.value,
            "curtailment_deferred": decision.curtailment_deferred,
            "reason_codes": list(decision.reason_codes),
        }

    def ingest_vibrations(
        self,
        turbine_id: str,
        raw_frames: list[RawAccelFrame],
        flush: bool = True,
        persist: bool = True,
        idempotency_prefix: str | None = None,
    ) -> dict[str, Any]:
        """Process a batch of raw accelerometer frames end-to-end and return summary."""
        pipe = self._get_or_init_pipeline(turbine_id, auto_seed=True)
        with pipe.lock:
            # Re-sync inside the processing lock so the whole batch runs against one
            # activation that cannot change until the batch completes.
            active = self._vault.get_active_baseline(turbine_id)
            pipe.sync_baseline(active)
            activation_id = pipe.activation_id
            ready = pipe.feed.ingest_batch(raw_frames)
            if flush:
                ready.extend(pipe.feed.flush())
            results: list[dict[str, Any]] = []
            for frame in ready:
                outcome = self._process_normalized_frame(
                    pipe,
                    frame,
                    persist=persist,
                    idempotency_prefix=idempotency_prefix,
                )
                if outcome is not None:
                    results.append(outcome)

            return {
                "turbine_id": turbine_id,
                "baseline_version": pipe.decider.active_baseline_version,
                "activation_id": activation_id,
                "ingested_frames": len(raw_frames),
                "evaluated_frames": len(results),
                "feed_metrics": pipe.feed.metrics_snapshot().to_dict(),
                "latest_decision": pipe.latest_decision.to_dict() if pipe.latest_decision else None,
                "readiness": pipe.readiness_snapshot(),
                "evaluations": results,
            }

    def get_turbine_health(self, turbine_id: str, history_limit: int = 20) -> dict[str, Any]:
        """Return active baseline info, live decision, and current-activation snapshot history.

        The baseline, in-memory scores, readiness, and persisted snapshots all describe
        the same activation because they are read together under the pipeline lock.
        Snapshots from earlier overhauls stay in the archive view only.
        """
        pipe, active, activation_id = self._locked_pipeline_snapshot(turbine_id)
        try:
            # Vault filtering joins on the same activation id captured under the lock.
            snapshots = self._vault.query_snapshots(turbine_id, active_only=True, limit=history_limit)
            archive = self._vault.query_snapshots(turbine_id, active_only=False, limit=history_limit)
            audit = self._vault.get_audit_log(turbine_id, limit=10)
            readiness = pipe.readiness_snapshot()
            archived_snapshots = [
                s.to_dict() for s in archive if s.activation_id != activation_id
            ]
            return {
                "turbine_id": turbine_id,
                "active_baseline": {
                    "baseline_id": active.baseline_id,
                    "version": active.version,
                    "revision": active.revision,
                    "activation_id": activation_id,
                    "notes": active.notes,
                },
                "current_tier": pipe.decider.current_tier.value,
                "latest_decision": pipe.latest_decision.to_dict() if pipe.latest_decision else None,
                "latest_health": pipe.latest_health.to_dict() if pipe.latest_health else None,
                "readiness": readiness,
                "feed_metrics": pipe.feed.metrics_snapshot().to_dict(),
                "regime_statistics": pipe.scaler.all_regime_statistics(),
                "active_snapshots": [s.to_dict() for s in snapshots],
                "archived_snapshots": archived_snapshots,
                "audit_log": [a.to_dict() for a in audit],
            }
        finally:
            pipe.lock.release()

    def get_turbine_shifts(self, turbine_id: str) -> dict[str, Any]:
        """Return current sliding-window regime distribution shift assessments."""
        pipe, active, activation_id = self._locked_pipeline_snapshot(turbine_id)
        try:
            alerts = [a.to_dict() for a in pipe.shift_monitor.current_alerts()]
            return {
                "turbine_id": turbine_id,
                "baseline_version": active.version,
                "revision": active.revision,
                "activation_id": activation_id,
                "readiness": pipe.readiness_snapshot(),
                "shifts": alerts,
            }
        finally:
            pipe.lock.release()

    def run_demo(self) -> dict[str, Any]:
        """Run an end-to-end sample workflow including EMI spike suppression and version upgrade."""
        turbine_id = "WTG-NORTH-014"
        base_v1 = default_baseline_for_turbine(turbine_id, notes="Initial commissioning baseline")
        try:
            active = self._vault.get_active_baseline(turbine_id)
        except VaultError:
            active = self.publish_baseline(base_v1, expected_revision=None, actor="demo", reason="bootstrap")

        t0 = 1733600000000
        frames = [
            RawAccelFrame(turbine_id, 1, t0 + 1000, 0.32, "g", 9.2, 13.8, "OK"),
            RawAccelFrame(turbine_id, 2, t0 + 2000, 3.25, "m/s^2", 9.3, 13.9, "OK"),
            RawAccelFrame(turbine_id, 4, t0 + 4000, 3.30, "m/s^2", 9.4, 14.0, "OK"),
            # Out-of-order delayed frame arriving before watermark closes
            RawAccelFrame(turbine_id, 3, t0 + 3000, 0.33, "g", 9.4, 14.0, "OK"),
            RawAccelFrame(turbine_id, 5, t0 + 5000, 3.18, "m/s^2", 9.5, 14.1, "OK"),
            RawAccelFrame(turbine_id, 6, t0 + 6000, 3.22, "m/s^2", 9.5, 14.1, "OK"),
            # Transient electromagnetic spike (64 m/s^2)
            RawAccelFrame(turbine_id, 7, t0 + 7000, 64.0, "m/s^2", 9.6, 14.1, "OK"),
            # Tri-state missingness samples
            RawAccelFrame(turbine_id, 8, t0 + 8000, None, "m/s^2", 9.5, 14.0, "MISSING"),
            RawAccelFrame(turbine_id, 9, t0 + 9000, 0.0, "m/s^2", 4.0, 7.0, "ZERO_READING"),
            RawAccelFrame(turbine_id, 10, t0 + 10000, 195.0, "m/s^2", 9.8, 14.2, "SENSOR_CLIPPED"),
            # Post-spike recovery followed by sustained bearing wear escalation
            RawAccelFrame(turbine_id, 11, t0 + 11000, 3.26, "m/s^2", 9.6, 14.1, "OK"),
            RawAccelFrame(turbine_id, 12, t0 + 12000, 5.8, "m/s^2", 9.8, 14.2, "OK"),
            RawAccelFrame(turbine_id, 13, t0 + 13000, 6.2, "m/s^2", 9.9, 14.3, "OK"),
            RawAccelFrame(turbine_id, 14, t0 + 14000, 6.6, "m/s^2", 10.0, 14.3, "OK"),
            RawAccelFrame(turbine_id, 15, t0 + 15000, 7.1, "m/s^2", 10.0, 14.4, "OK"),
            RawAccelFrame(turbine_id, 16, t0 + 16000, 7.6, "m/s^2", 10.1, 14.4, "OK"),
        ]
        ingest_summary = self.ingest_vibrations(
            turbine_id,
            frames,
            flush=True,
            persist=True,
            idempotency_prefix=f"demo-rev{active.revision}",
        )

        # Demonstrate post-overhaul baseline version upgrade isolating older snapshots.
        upgraded_baseline = GearboxBaseline(
            turbine_id=turbine_id,
            baseline_id=f"BL-{turbine_id}-OVERHAUL",
            version=active.version + 1,
            revision=active.revision + 1,
            calibration_slope=active.calibration_slope,
            calibration_intercept=active.calibration_intercept,
            calibration_temperature=active.calibration_temperature,
            ood_z_threshold=active.ood_z_threshold,
            regimes=active.regimes,
            notes="Post-overhaul bearing replacement baseline",
        )
        v2 = self.publish_baseline(
            upgraded_baseline,
            expected_revision=active.revision,
            actor="demo",
            reason="post-overhaul baseline reset",
        )
        post_overhaul = self.ingest_vibrations(
            turbine_id,
            [
                RawAccelFrame(turbine_id, 101, t0 + 20000, 3.15, "m/s^2", 9.5, 14.0, "OK"),
                RawAccelFrame(turbine_id, 102, t0 + 21000, 0.32, "g", 9.6, 14.0, "OK"),
            ],
            flush=True,
            persist=True,
            idempotency_prefix=f"demo-post-v{v2.version}",
        )
        health_view = self.get_turbine_health(turbine_id, history_limit=10)
        return {
            "status": "ok",
            "turbine_id": turbine_id,
            "pre_overhaul_summary": {
                "baseline_version": ingest_summary["baseline_version"],
                "evaluated_frames": ingest_summary["evaluated_frames"],
                "latest_decision": ingest_summary["latest_decision"],
                "feed_metrics": ingest_summary["feed_metrics"],
            },
            "post_overhaul_baseline": {
                "version": v2.version,
                "revision": v2.revision,
            },
            "post_overhaul_decision": post_overhaul["latest_decision"],
            "active_snapshot_count_after_upgrade": len(health_view["active_snapshots"]),
        }

    def run_bench(self, items: int = 1500) -> BenchReport:
        """Benchmark full 8-module streaming pipeline latency and bounded memory."""
        turbine_id = "WTG-BENCH-001"
        baseline = default_baseline_for_turbine(turbine_id, notes="Benchmark baseline")
        pipe = _TurbinePipeline(baseline)
        rng = random.Random(9418)
        t_base = 1733700000000

        def step(idx: int) -> None:
            regime_choice = idx % 3
            if regime_choice == 0:
                wind, rpm, mean_v = 5.5, 8.8, 1.85
            elif regime_choice == 1:
                wind, rpm, mean_v = 10.2, 14.2, 3.20
            else:
                wind, rpm, mean_v = 16.4, 18.5, 4.95
            val = mean_v + rng.gauss(0.0, 0.35)
            if idx % 97 == 0 and idx > 10:
                val += 48.0  # injected electromagnetic spike
            unit = "g" if idx % 2 == 0 else "m/s^2"
            raw_val = val / 9.80665 if unit == "g" else val
            frame = RawAccelFrame(
                turbine_id=turbine_id,
                seq=idx + 1,
                ts_ms=t_base + idx * 500,
                value=raw_val,
                unit=unit,
                wind_mps=wind,
                rpm=rpm,
                status="OK",
            )
            ready = pipe.feed.ingest(frame)
            for norm in ready:
                self._process_normalized_frame(pipe, norm, persist=False)

        harness = BenchmarkHarness()
        return harness.run(items=items, step_fn=step, warmup=48)

    def run_regime_switch_stress(
        self,
        items: int = 2400,
        switch_every: int = 200,
        p95_limit_ms: float = 3.0,
        memory_limit_bytes: int = 2 * 1024 * 1024,
    ) -> dict[str, Any]:
        """Long-stream stress test with repeated baseline activations (publish/rollback).

        Measures single-frame P95 latency and peak traced memory across a stream that
        keeps switching the active baseline, exercising activation epoch propagation,
        warmup readiness gating, and bounded-window resets. Operational limits:
        P95 <= ``p95_limit_ms`` and peak memory <= ``memory_limit_bytes``.
        """
        turbine_id = "WTG-STRESS-001"
        baseline = default_baseline_for_turbine(turbine_id, notes="Stress baseline")
        pipe = _TurbinePipeline(baseline)
        rng = random.Random(77123)
        t_base = 1733800000000
        activation_switches = 0
        versions_seen: list[int] = []
        current_baseline = baseline

        def _next_baseline(prev: GearboxBaseline) -> GearboxBaseline:
            nonlocal activation_switches
            activation_switches += 1
            # Even switches publish a new version; odd switches roll back to the
            # prior version while still creating a fresh activation (new revision).
            if activation_switches % 2 == 0:
                next_version = prev.version + 1
            else:
                next_version = max(1, prev.version - 1)
            return GearboxBaseline(
                turbine_id=turbine_id,
                baseline_id=f"BL-STRESS-{activation_switches}",
                version=next_version,
                revision=prev.revision + 1,
                calibration_slope=prev.calibration_slope,
                calibration_intercept=prev.calibration_intercept,
                calibration_temperature=prev.calibration_temperature,
                ood_z_threshold=prev.ood_z_threshold,
                regimes=prev.regimes,
                notes=f"stress activation {activation_switches}",
            )

        def step(idx: int) -> None:
            nonlocal current_baseline
            if idx > 0 and idx % switch_every == 0:
                current_baseline = _next_baseline(current_baseline)
                pipe.sync_baseline(current_baseline)
                versions_seen.append(current_baseline.version)
            regime_choice = idx % 3
            if regime_choice == 0:
                wind, rpm, mean_v = 5.5, 8.8, 1.85
            elif regime_choice == 1:
                wind, rpm, mean_v = 10.2, 14.2, 3.20
            else:
                wind, rpm, mean_v = 16.4, 18.5, 4.95
            val = mean_v + rng.gauss(0.0, 0.35)
            if idx % 97 == 0 and idx > 10:
                val += 48.0
            unit = "g" if idx % 2 == 0 else "m/s^2"
            raw_val = val / 9.80665 if unit == "g" else val
            frame = RawAccelFrame(
                turbine_id=turbine_id,
                seq=idx + 1,
                ts_ms=t_base + idx * 500,
                value=raw_val,
                unit=unit,
                wind_mps=wind,
                rpm=rpm,
                status="OK",
            )
            ready = pipe.feed.ingest(frame)
            for norm in ready:
                self._process_normalized_frame(pipe, norm, persist=False)

        harness = BenchmarkHarness()
        report = harness.run(items=items, step_fn=step, warmup=48)
        within_p95 = report.p95_ms <= p95_limit_ms
        within_memory = report.peak_memory_bytes <= memory_limit_bytes
        return {
            "status": "ok" if (within_p95 and within_memory) else "limit_exceeded",
            "items_processed": report.items_processed,
            "activation_switches": activation_switches,
            "distinct_versions": len(set(versions_seen)) + 1,
            "p95_ms": report.p95_ms,
            "p95_limit_ms": p95_limit_ms,
            "p95_within_limit": within_p95,
            "peak_memory_bytes": report.peak_memory_bytes,
            "memory_limit_bytes": memory_limit_bytes,
            "memory_within_limit": within_memory,
            "throughput_items_per_sec": report.throughput_items_per_sec,
            "bench_report": report.to_dict(),
        }

    def run_fuzz(self, seed: int = 202611, trials_per_probe: int = 12) -> FuzzReport:
        """Execute adversarial probes covering EMI spikes, affine invariance, chunks, and extremes."""

        def probe_impulse_suppression(rng: random.Random) -> tuple[bool, int, list[str], list[str]]:
            trimmer = StreamingImpulseTrimmer(TrimmerConfig(window_size=32))
            for i in range(20):
                trimmer.process(rng.gauss(0.0, 0.5), seq=i, ts_ms=1000 + i * 100)
            spike_val = rng.uniform(25.0, 120.0) * rng.choice([-1.0, 1.0])
            res = trimmer.process(spike_val, seq=21, ts_ms=3100)
            after = trimmer.process(rng.gauss(0.0, 0.5), seq=22, ts_ms=3200)
            ok = (
                res.kind == ImpulseKind.TRANSIENT_EMI_SPIKE
                and res.is_suppressed
                and abs(res.trimmed_value) < abs(spike_val) * 0.35
                and after.kind == ImpulseKind.CLEAN
                and trimmer.window_length <= 32
            )
            msgs = [] if ok else [f"Impulse not properly suppressed: kind={res.kind}, trimmed={res.trimmed_value}"]
            return ok, (1 if res.is_suppressed else 0), (["TRANSIENT_EMI_SUPPRESSED"] if res.is_suppressed else []), msgs

        def probe_affine_invariance(rng: random.Random) -> tuple[bool, int, list[str], list[str]]:
            base = default_baseline_for_turbine("WTG-FUZZ-AFF")
            gain = rng.uniform(0.25, 25.0)
            offset = rng.uniform(-500.0, 500.0)
            transformed = RegimeBandScaler.affine_transform_baseline(base, gain=gain, offset=offset)
            s1 = RegimeBandScaler(base)
            s2 = RegimeBandScaler(transformed)
            max_err = 0.0
            for idx in range(15):
                x = rng.uniform(1.0, 8.0)
                wind = rng.choice([5.0, 10.0, 16.0])
                rpm = 8.0 if wind < 7.5 else (14.0 if wind < 13.5 else 18.0)
                f1 = NormalizedAccelFrame("WTG-FUZZ-AFF", idx, 1000 + idx * 100, x, AccelUnit.MPS2, wind, rpm, ChannelState.OK)
                f2 = NormalizedAccelFrame("WTG-FUZZ-AFF", idx, 1000 + idx * 100, gain * x + offset, AccelUnit.MPS2, wind, rpm, ChannelState.OK)
                r1 = s1.scale_frame(f1)
                r2 = s2.scale_frame(f2)
                if r1 is None or r2 is None:
                    return False, 0, [], ["Unexpected None scaled result"]
                max_err = max(max_err, abs(r1.normalized_z - r2.normalized_z))
            ok = max_err < 1e-9
            return ok, 0, [], ([] if ok else [f"Affine invariance drift {max_err}"])

        def probe_chunk_permutation(rng: random.Random) -> tuple[bool, int, list[str], list[str]]:
            dc_offset = rng.choice([0.0, 1e6, 1e9])
            values = [dc_offset + rng.gauss(0.0, 2.5) for _ in range(rng.randint(40, 120))]
            whole = OnlineMomentAccumulator()
            whole.update_many(values)
            w_snap = whole.snapshot()

            shuffled = list(values)
            rng.shuffle(shuffled)
            n_chunks = rng.randint(2, 7)
            merged = OnlineMomentAccumulator()
            chunk_size = max(1, len(shuffled) // n_chunks)
            for start in range(0, len(shuffled), chunk_size):
                part = OnlineMomentAccumulator()
                part.update_many(shuffled[start : start + chunk_size])
                merged = merged.merge(part)
            m_snap = merged.snapshot()

            mean_err = abs(w_snap.mean - m_snap.mean)
            var_err = abs(w_snap.variance - m_snap.variance)
            tol_mean = 1e-6 * max(1.0, abs(dc_offset) * 1e-9)
            ok = w_snap.count == m_snap.count and mean_err < tol_mean and var_err < 1e-6
            return ok, 0, [], ([] if ok else [f"Chunk merge mismatch mean_err={mean_err}, var_err={var_err}"])

        def probe_extreme_values(rng: random.Random) -> tuple[bool, int, list[str], list[str]]:
            codes: list[str] = []
            quarantines = 0
            extreme_z = rng.choice([-1500.0, -750.0, 0.0, 750.0, 1500.0])
            p = safe_sigmoid(extreme_z)
            lp = safe_log_sigmoid(extreme_z)
            sm = safe_softmax([extreme_z, extreme_z - 2.0, -extreme_z])
            if not (0.0 <= p <= 1.0 and math.isfinite(lp) and abs(sum(sm) - 1.0) < 1e-9):
                return False, 0, codes, [f"Non-finite calibration output for z={extreme_z}"]

            # Test malformed/late/clipped feed handling without crash.
            feed = AccelFeedProcessor(FeedConfig(max_buffer_frames=8, watermark_delay_ms=500))
            base_ts = 1733800000000
            for i in range(12):
                feed.ingest(RawAccelFrame("WTG-EXT", i + 1, base_ts + i * 200, float(i), "m/s^2", 9.0, 13.0, "OK"))
            # Very late frame should be quarantined cleanly.
            feed.ingest(RawAccelFrame("WTG-EXT", 999, base_ts - 5000, 3.0, "m/s^2", 9.0, 13.0, "OK"))
            q_events = feed.quarantined_events()
            quarantines += len(q_events)
            codes.extend(ev.code.value for ev in q_events)

            try:
                feed.ingest(RawAccelFrame("WTG-EXT", 1000, base_ts + 5000, 1.0, "bad_unit", 9.0, 13.0, "OK"))
                return False, quarantines, codes, ["Expected FeedError on invalid unit"]
            except FeedError as exc:
                codes.append(exc.code.value)
                quarantines += 1
            return True, quarantines, codes, []

        harness = FuzzHarness()
        return harness.run(
            probes={
                "impulse_suppression": probe_impulse_suppression,
                "affine_invariance": probe_affine_invariance,
                "permutation_chunk_equivalence": probe_chunk_permutation,
                "extreme_value_stability": probe_extreme_values,
            },
            seed=seed,
            trials_per_probe=trials_per_probe,
        )


def load_workload_fixture(fixture_path: str | Path | None = None) -> dict[str, Any]:
    """Load the bundled sample workload JSON if present."""
    if fixture_path is not None:
        path = Path(fixture_path)
    else:
        path = Path(__file__).resolve().parents[2] / "fixtures" / "sample_workload.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
