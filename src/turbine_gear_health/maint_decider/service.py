"""Maintenance tier arbiter balancing protective shutdown against gust-induced curtailment."""

from __future__ import annotations

from collections import deque
import statistics

from turbine_gear_health.health_calibrator.contracts import CalibratedHealth
from turbine_gear_health.impulse_trimmer.contracts import ImpulseKind
from turbine_gear_health.regime_shift.contracts import RegimeShiftAlert, ShiftLevel
from turbine_gear_health.turbine_vault.contracts import GearboxBaseline

from .contracts import (
    DeciderConfig,
    DecisionError,
    DecisionErrorCode,
    MaintenanceDecision,
    MaintenanceTier,
    StaleScoreRecord,
)

_TIER_ORDER = {
    MaintenanceTier.NORMAL: 0,
    MaintenanceTier.WATCH: 1,
    MaintenanceTier.SCHEDULE_MAINT: 2,
    MaintenanceTier.EMERGENCY_STOP: 3,
}

_ACTION_MAP = {
    MaintenanceTier.NORMAL: "Continue routine SCADA vibration polling",
    MaintenanceTier.WATCH: "Increase high-frequency spectral sampling and inspect oil temperature",
    MaintenanceTier.SCHEDULE_MAINT: "Dispatch field crew for gearbox borescope and bearing clearance check",
    MaintenanceTier.EMERGENCY_STOP: "Initiate protective pitch-feather curtailment and lock rotor brake",
}


class MaintenanceTierArbiter:
    """Arbitrates maintenance tiers with gust hysteresis and strict baseline version checks."""

    def __init__(
        self,
        baseline: GearboxBaseline,
        config: DeciderConfig | None = None,
    ) -> None:
        self._config = config or DeciderConfig()
        self._baseline = baseline
        self._current_tier: MaintenanceTier = MaintenanceTier.NORMAL
        self._wind_history: deque[float] = deque(maxlen=8)
        self._high_risk_streak: int = 0
        self._recovery_streak: int = 0
        self._stale_quarantine: deque[StaleScoreRecord] = deque(
            maxlen=self._config.max_stale_quarantine
        )
        self._decision_count: int = 0

    @property
    def active_baseline_version(self) -> int:
        return self._baseline.version

    @property
    def current_tier(self) -> MaintenanceTier:
        return self._current_tier

    @property
    def decision_count(self) -> int:
        return self._decision_count

    def sync_baseline(self, new_baseline: GearboxBaseline) -> bool:
        """Propagate baseline upgrade or rollback, resetting escalation hysteresis state."""
        if new_baseline.turbine_id != self._baseline.turbine_id:
            raise DecisionError(
                DecisionErrorCode.TURBINE_MISMATCH,
                f"Baseline turbine {new_baseline.turbine_id} mismatches {self._baseline.turbine_id}",
            )
        changed = (
            new_baseline.version != self._baseline.version
            or new_baseline.revision != self._baseline.revision
        )
        self._baseline = new_baseline
        if changed:
            self._current_tier = MaintenanceTier.NORMAL
            self._wind_history.clear()
            self._high_risk_streak = 0
            self._recovery_streak = 0
        return changed

    def _detect_gust_transient(self, wind_mps: float) -> bool:
        if len(self._wind_history) < 2:
            self._wind_history.append(wind_mps)
            return False
        ref_wind = statistics.median(self._wind_history)
        is_gust = abs(wind_mps - ref_wind) >= self._config.gust_wind_delta_mps
        self._wind_history.append(wind_mps)
        return is_gust

    def _verify_versions(
        self,
        health: CalibratedHealth,
        shift: RegimeShiftAlert,
    ) -> None:
        if health.turbine_id != self._baseline.turbine_id:
            raise DecisionError(
                DecisionErrorCode.TURBINE_MISMATCH,
                f"Health record for {health.turbine_id} mismatches arbiter {self._baseline.turbine_id}",
            )
        if health.baseline_version != self._baseline.version:
            self._stale_quarantine.append(
                StaleScoreRecord(
                    turbine_id=health.turbine_id,
                    seq=health.seq,
                    received_version=health.baseline_version,
                    active_version=self._baseline.version,
                    source="health_calibrator",
                    ts_ms=health.ts_ms,
                )
            )
            raise DecisionError(
                DecisionErrorCode.STALE_BASELINE_VERSION,
                f"Stale health baseline v{health.baseline_version}; active is v{self._baseline.version}",
            )
        if shift.baseline_version != self._baseline.version:
            self._stale_quarantine.append(
                StaleScoreRecord(
                    turbine_id=shift.turbine_id,
                    seq=health.seq,
                    received_version=shift.baseline_version,
                    active_version=self._baseline.version,
                    source="regime_shift",
                    ts_ms=shift.ts_ms,
                )
            )
            raise DecisionError(
                DecisionErrorCode.STALE_BASELINE_VERSION,
                f"Stale shift baseline v{shift.baseline_version}; active is v{self._baseline.version}",
            )

    def decide(
        self,
        health: CalibratedHealth,
        shift: RegimeShiftAlert,
    ) -> MaintenanceDecision:
        """Produce a maintenance tier directive from calibrated health and shift state."""
        self._verify_versions(health, shift)

        cfg = self._config
        reasons: list[str] = []
        is_gust = self._detect_gust_transient(health.wind_mps)
        is_sustained = health.impulse_kind == ImpulseKind.SUSTAINED_DEGRADATION.value
        is_emi = health.impulse_kind == ImpulseKind.TRANSIENT_EMI_SPIKE.value

        if is_emi:
            reasons.append("TRANSIENT_EMI_SUPPRESSED")
        if is_sustained:
            reasons.append("SUSTAINED_BEARING_DEGRADATION")
        if health.ood_flag:
            reasons.append(f"OOD_{health.ood_reason.value}")
        if shift.level != ShiftLevel.NONE:
            reasons.append(f"REGIME_SHIFT_{shift.level.value}")
        if is_gust:
            reasons.append("GUST_TRANSIENT_DETECTED")

        # Track sustained high-risk confirmation streak.
        if health.failure_risk >= cfg.schedule_risk or is_sustained:
            self._high_risk_streak += 1
            self._recovery_streak = 0
        elif health.failure_risk < cfg.watch_risk and shift.level == ShiftLevel.NONE:
            self._high_risk_streak = 0
            self._recovery_streak += 1
        else:
            self._high_risk_streak = max(0, self._high_risk_streak - 1)
            self._recovery_streak = 0

        # Determine raw target tier before gust protection and hysteresis.
        candidate = MaintenanceTier.NORMAL
        if health.failure_risk >= cfg.emergency_risk or (
            is_sustained and health.ood_flag and shift.level == ShiftLevel.CRITICAL
        ):
            candidate = MaintenanceTier.EMERGENCY_STOP
        elif health.failure_risk >= cfg.schedule_risk or shift.level == ShiftLevel.CRITICAL or (
            is_sustained and health.failure_risk >= cfg.watch_risk
        ):
            candidate = MaintenanceTier.SCHEDULE_MAINT
        elif health.failure_risk >= cfg.watch_risk or shift.level in (ShiftLevel.WATCH, ShiftLevel.ALERT) or health.ood_flag:
            candidate = MaintenanceTier.WATCH

        # Protect against false emergency curtailment during unconfirmed gust transients or EMI spikes.
        curtailment_deferred = False
        if candidate == MaintenanceTier.EMERGENCY_STOP:
            confirmed = self._high_risk_streak >= cfg.confirm_frames
            if (is_gust or is_emi) and not (is_sustained and confirmed):
                candidate = MaintenanceTier.WATCH if is_emi else MaintenanceTier.SCHEDULE_MAINT
                curtailment_deferred = True
                reasons.append("CURTAILMENT_DEFERRED_TRANSIENT")
            elif not confirmed and not (is_sustained and health.failure_risk >= 0.95):
                candidate = MaintenanceTier.SCHEDULE_MAINT
                curtailment_deferred = True
                reasons.append("AWAITING_MULTI_FRAME_CONFIRMATION")

        if is_emi and candidate == MaintenanceTier.SCHEDULE_MAINT and not is_sustained:
            candidate = MaintenanceTier.WATCH
            curtailment_deferred = True
            reasons.append("EMI_SPIKE_DAMPENED")

        # Apply hysteresis: immediate escalation, gradual recovery after consecutive clean frames.
        if _TIER_ORDER[candidate] >= _TIER_ORDER[self._current_tier]:
            final_tier = candidate
        elif self._recovery_streak >= cfg.recovery_frames:
            final_tier = candidate
            reasons.append("HYSTERESIS_RECOVERY_CONFIRMED")
        else:
            final_tier = self._current_tier
            reasons.append("HYSTERESIS_HOLD")

        if not reasons:
            reasons.append("NOMINAL_OPERATION")

        self._current_tier = final_tier
        self._decision_count += 1

        return MaintenanceDecision(
            turbine_id=health.turbine_id,
            seq=health.seq,
            ts_ms=health.ts_ms,
            baseline_version=self._baseline.version,
            tier=final_tier,
            health_score=health.health_score,
            failure_risk=health.failure_risk,
            shift_level=shift.level.value,
            is_gust_transient=is_gust,
            curtailment_deferred=curtailment_deferred,
            sustained_confirm_streak=self._high_risk_streak,
            reason_codes=tuple(reasons),
            recommended_action=_ACTION_MAP[final_tier],
        )

    def stale_quarantine_records(self) -> list[StaleScoreRecord]:
        return list(self._stale_quarantine)
