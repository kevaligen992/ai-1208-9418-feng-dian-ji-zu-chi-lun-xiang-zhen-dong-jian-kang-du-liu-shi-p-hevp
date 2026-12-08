"""Numerically stable failure-risk calibration and out-of-distribution detection."""

from __future__ import annotations

import math
from typing import Sequence

from turbine_gear_health.band_scaler.contracts import ScaledVibration
from turbine_gear_health.impulse_trimmer.contracts import ImpulseKind, TrimmedReading
from turbine_gear_health.turbine_vault.contracts import GearboxBaseline

from .contracts import (
    CalibratedHealth,
    CalibratorError,
    CalibratorErrorCode,
    OodReason,
)


def safe_sigmoid(x: float) -> float:
    """Overflow/underflow-safe logistic sigmoid guaranteed finite in [0.0, 1.0]."""
    if not isinstance(x, (int, float)) or not math.isfinite(x):
        raise CalibratorError(CalibratorErrorCode.NON_FINITE_SCORE, f"Non-finite logit: {x!r}")
    val = float(x)
    if val >= 0.0:
        if val > 700.0:
            return 1.0
        z = math.exp(-val)
        return 1.0 / (1.0 + z)
    if val < -700.0:
        return 0.0
    z = math.exp(val)
    return z / (1.0 + z)


def safe_log_sigmoid(x: float) -> float:
    """Numerically stable log(sigmoid(x)) avoiding underflow to -inf on large negative logits."""
    if not isinstance(x, (int, float)) or not math.isfinite(x):
        raise CalibratorError(CalibratorErrorCode.NON_FINITE_SCORE, f"Non-finite logit: {x!r}")
    val = float(x)
    if val >= 0.0:
        if val > 700.0:
            return 0.0
        return -math.log1p(math.exp(-val))
    if val < -700.0:
        return val
    return val - math.log1p(math.exp(val))


def safe_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Max-shifted log-sum-exp softmax immune to overflow/underflow for arbitrary finite logits."""
    if not logits:
        raise CalibratorError(CalibratorErrorCode.INVALID_LOGITS, "Logits sequence cannot be empty")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise CalibratorError(CalibratorErrorCode.INVALID_LOGITS, "temperature must be finite > 0")
    scaled: list[float] = []
    for item in logits:
        if not isinstance(item, (int, float)) or not math.isfinite(item):
            raise CalibratorError(
                CalibratorErrorCode.NON_FINITE_SCORE,
                f"Non-finite logit entry: {item!r}",
            )
        scaled.append(float(item) / temperature)

    max_logit = max(scaled)
    shifted = [v - max_logit for v in scaled]
    exps = [0.0 if s < -745.0 else math.exp(s) for s in shifted]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(scaled)
        return [uniform for _ in scaled]
    return [e / denom for e in exps]


class HealthRiskCalibrator:
    """Calibrates trimmed vibration severity into bounded gearbox failure risk and OOD flags."""

    def __init__(self, baseline: GearboxBaseline) -> None:
        self._baseline = baseline
        self._calibrated_count: int = 0
        self._ood_count: int = 0

    @property
    def active_baseline_version(self) -> int:
        return self._baseline.version

    @property
    def calibrated_count(self) -> int:
        return self._calibrated_count

    @property
    def ood_count(self) -> int:
        return self._ood_count

    def sync_baseline(self, new_baseline: GearboxBaseline) -> bool:
        """Bind calibrator to updated baseline version and reset counters on version change."""
        if new_baseline.turbine_id != self._baseline.turbine_id:
            raise CalibratorError(
                CalibratorErrorCode.BASELINE_VERSION_MISMATCH,
                f"Baseline turbine {new_baseline.turbine_id} mismatches {self._baseline.turbine_id}",
            )
        changed = (
            new_baseline.version != self._baseline.version
            or new_baseline.revision != self._baseline.revision
        )
        self._baseline = new_baseline
        if changed:
            self._calibrated_count = 0
            self._ood_count = 0
        return changed

    def _compute_tier_probabilities(self, severity: float) -> dict[str, float]:
        """Compute soft probabilities across the four maintenance risk bands."""
        # Centers for NORMAL (~0.5), WATCH (~2.2), SCHEDULE_MAINT (~4.0), EMERGENCY_STOP (~6.0).
        centers = (0.5, 2.2, 4.0, 6.0)
        names = ("NORMAL", "WATCH", "SCHEDULE_MAINT", "EMERGENCY_STOP")
        # Negative squared distance logits scaled by calibration temperature.
        logits = [-0.5 * ((severity - c) ** 2) for c in centers]
        probs = safe_softmax(logits, temperature=self._baseline.calibration_temperature)
        return dict(zip(names, probs))

    def _evaluate_ood(
        self,
        scaled: ScaledVibration,
        trimmed: TrimmedReading,
        effective_severity: float,
    ) -> tuple[bool, OodReason]:
        threshold = self._baseline.ood_z_threshold
        if trimmed.kind == ImpulseKind.CLIPPED_SATURATION:
            return True, OodReason.SENSOR_CLIPPED
        if trimmed.kind == ImpulseKind.SUSTAINED_DEGRADATION and (
            effective_severity >= threshold * 0.75 or abs(trimmed.residual_z) >= threshold * 0.75
        ):
            return True, OodReason.SUSTAINED_RESIDUAL_EXCURSION
        if abs(trimmed.trimmed_value) >= threshold:
            return True, OodReason.EXTREME_VIBRATION_Z
        return False, OodReason.NONE

    def calibrate(
        self,
        scaled: ScaledVibration,
        trimmed: TrimmedReading,
    ) -> CalibratedHealth:
        """Transform a regime-scaled, impulse-trimmed sample into calibrated failure risk."""
        if scaled.baseline_version != self._baseline.version:
            raise CalibratorError(
                CalibratorErrorCode.BASELINE_VERSION_MISMATCH,
                f"Scaled vibration version v{scaled.baseline_version} != active v{self._baseline.version}",
            )
        if not math.isfinite(scaled.normalized_z) or not math.isfinite(trimmed.trimmed_value):
            raise CalibratorError(
                CalibratorErrorCode.NON_FINITE_SCORE,
                "Calibrator requires finite normalized_z and trimmed_value",
            )

        # Positive vibration excess drives risk; minor negative fluctuations stay near baseline.
        base_severity = max(0.0, trimmed.trimmed_value)
        if trimmed.kind == ImpulseKind.SUSTAINED_DEGRADATION:
            persistence_boost = 0.35 * min(trimmed.consecutive_elevated, 8)
            effective_severity = base_severity + persistence_boost
        elif trimmed.kind == ImpulseKind.TRANSIENT_EMI_SPIKE:
            # Transient EMI spike was Huber-winsorized; apply mild damping to prevent false trips.
            effective_severity = min(base_severity, 2.25)
        elif trimmed.kind == ImpulseKind.CLIPPED_SATURATION:
            effective_severity = max(base_severity, 2.8)
        else:
            effective_severity = base_severity

        slope = self._baseline.calibration_slope
        intercept = self._baseline.calibration_intercept
        temp = self._baseline.calibration_temperature
        raw_logit = (slope * effective_severity + intercept) / temp

        failure_risk = safe_sigmoid(raw_logit)
        log_risk = safe_log_sigmoid(raw_logit)
        health_score = max(0.0, min(100.0, 100.0 * (1.0 - failure_risk)))
        tier_probs = self._compute_tier_probabilities(effective_severity)
        ood_flag, ood_reason = self._evaluate_ood(scaled, trimmed, effective_severity)

        self._calibrated_count += 1
        if ood_flag:
            self._ood_count += 1

        return CalibratedHealth(
            turbine_id=scaled.turbine_id,
            seq=scaled.seq,
            ts_ms=scaled.ts_ms,
            baseline_version=self._baseline.version,
            regime=scaled.regime.value,
            effective_severity=effective_severity,
            raw_logit=raw_logit,
            failure_risk=failure_risk,
            health_score=health_score,
            tier_probabilities=tier_probs,
            log_risk=log_risk,
            ood_flag=ood_flag,
            ood_reason=ood_reason,
            impulse_kind=trimmed.kind.value,
            was_suppressed=trimmed.is_suppressed,
            wind_mps=scaled.wind_mps,
            rpm=scaled.rpm,
        )

    def calibrate_raw_score(self, severity_score: float) -> tuple[float, float, float]:
        """Directly calibrate a scalar severity score into (failure_risk, health_score, log_risk)."""
        if not isinstance(severity_score, (int, float)) or not math.isfinite(severity_score):
            raise CalibratorError(
                CalibratorErrorCode.NON_FINITE_SCORE,
                f"Non-finite severity_score: {severity_score!r}",
            )
        logit = (
            self._baseline.calibration_slope * float(severity_score)
            + self._baseline.calibration_intercept
        ) / self._baseline.calibration_temperature
        risk = safe_sigmoid(logit)
        log_risk = safe_log_sigmoid(logit)
        health = max(0.0, min(100.0, 100.0 * (1.0 - risk)))
        return risk, health, log_risk
