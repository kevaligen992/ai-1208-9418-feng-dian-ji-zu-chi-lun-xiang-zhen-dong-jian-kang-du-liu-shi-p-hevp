"""Unit tests for maint_decider gust-transient dampening, hysteresis, and stale version guard."""

from __future__ import annotations

import unittest

from turbine_gear_health.health_calibrator import CalibratedHealth, OodReason
from turbine_gear_health.impulse_trimmer import ImpulseKind
from turbine_gear_health.maint_decider import (
    DeciderConfig,
    DecisionError,
    DecisionErrorCode,
    MaintenanceTier,
    MaintenanceTierArbiter,
)
from turbine_gear_health.regime_shift import RegimeShiftAlert, ShiftLevel
from turbine_gear_health.runtime import default_baseline_for_turbine
from turbine_gear_health.turbine_vault import GearboxBaseline


class TestMaintDecider(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = default_baseline_for_turbine("WTG-DEC-1")
        self.arbiter = MaintenanceTierArbiter(
            self.baseline,
            DeciderConfig(confirm_frames=3, recovery_frames=3, gust_wind_delta_mps=4.5),
        )

    def _health(
        self,
        risk: float,
        wind_mps: float = 10.0,
        kind: ImpulseKind = ImpulseKind.CLEAN,
        ood: bool = False,
        version: int = 1,
        seq: int = 1,
    ) -> CalibratedHealth:
        return CalibratedHealth(
            turbine_id="WTG-DEC-1",
            seq=seq,
            ts_ms=1000 + seq * 100,
            baseline_version=version,
            regime="RATED_WIND",
            effective_severity=risk * 6.0,
            raw_logit=risk * 5.0 - 2.0,
            failure_risk=risk,
            health_score=100.0 * (1.0 - risk),
            tier_probabilities={"NORMAL": 1.0 - risk, "WATCH": risk, "SCHEDULE_MAINT": 0.0, "EMERGENCY_STOP": 0.0},
            log_risk=-0.2,
            ood_flag=ood,
            ood_reason=OodReason.EXTREME_VIBRATION_Z if ood else OodReason.NONE,
            impulse_kind=kind.value,
            was_suppressed=(kind == ImpulseKind.TRANSIENT_EMI_SPIKE),
            wind_mps=wind_mps,
            rpm=14.0,
        )

    def _shift(self, level: ShiftLevel = ShiftLevel.NONE, version: int = 1) -> RegimeShiftAlert:
        return RegimeShiftAlert(
            turbine_id="WTG-DEC-1",
            baseline_version=version,
            regime="RATED_WIND",
            window_samples=30,
            psi_score=0.05,
            js_divergence=0.02,
            ks_distance=0.05,
            shift_score=0.04,
            level=level,
            empty_bin_count=0,
            active_regime_count=1,
            is_single_regime_mode=True,
            ts_ms=2000,
        )

    def test_nominal_operation_stays_normal(self) -> None:
        dec = self.arbiter.decide(self._health(0.10, wind_mps=9.5, seq=1), self._shift())
        self.assertEqual(dec.tier, MaintenanceTier.NORMAL)
        self.assertFalse(dec.curtailment_deferred)
        self.assertFalse(dec.is_gust_transient)

    def test_gust_transient_defers_false_emergency_curtailment(self) -> None:
        # Establish calm wind baseline around 9.5 m/s.
        self.arbiter.decide(self._health(0.10, wind_mps=9.4, seq=1), self._shift())
        self.arbiter.decide(self._health(0.12, wind_mps=9.6, seq=2), self._shift())
        # Sudden 6.5 m/s wind gust triggers high momentary vibration score.
        gust_dec = self.arbiter.decide(self._health(0.91, wind_mps=16.0, seq=3), self._shift())
        self.assertTrue(gust_dec.is_gust_transient)
        self.assertTrue(gust_dec.curtailment_deferred)
        self.assertNotEqual(gust_dec.tier, MaintenanceTier.EMERGENCY_STOP)
        self.assertIn("CURTAILMENT_DEFERRED_TRANSIENT", gust_dec.reason_codes)

    def test_confirmed_sustained_degradation_escalates_to_emergency_stop(self) -> None:
        decisions = []
        # Warmup (first warmup_min_samples frames) intentionally caps escalation so a
        # freshly activated baseline cannot trip emergency curtailment on a few frames.
        for i in range(1, 10):
            decisions.append(
                self.arbiter.decide(
                    self._health(0.92, wind_mps=10.2, kind=ImpulseKind.SUSTAINED_DEGRADATION, ood=True, seq=i),
                    self._shift(ShiftLevel.CRITICAL),
                )
            )
        self.assertEqual(decisions[-1].tier, MaintenanceTier.EMERGENCY_STOP)
        self.assertFalse(decisions[-1].curtailment_deferred)
        self.assertGreaterEqual(decisions[-1].sustained_confirm_streak, 3)
        self.assertTrue(decisions[-1].evidence_ready)
        self.assertTrue(decisions[-1].samples_since_activation >= 6)

    def test_warmup_gate_caps_escalation_until_enough_fresh_readings(self) -> None:
        # Immediately after activation, severe readings must not reach EMERGENCY_STOP:
        # the system flags the tier provisional because post-activation samples are few.
        warmup_decisions = []
        for i in range(1, 4):
            warmup_decisions.append(
                self.arbiter.decide(
                    self._health(0.95, wind_mps=10.2, kind=ImpulseKind.SUSTAINED_DEGRADATION, ood=True, seq=i),
                    self._shift(ShiftLevel.CRITICAL),
                )
            )
        for dec in warmup_decisions:
            self.assertNotEqual(dec.tier, MaintenanceTier.EMERGENCY_STOP)
            self.assertFalse(dec.evidence_ready)
            self.assertIn("ACTIVATION_WARMUP", dec.warmup_reasons)
            self.assertEqual(dec.activation_id, 1)

        # Once enough fresh readings accumulate, the cap lifts and the hazard confirms.
        later = None
        for i in range(4, 9):
            later = self.arbiter.decide(
                self._health(0.95, wind_mps=10.2, kind=ImpulseKind.SUSTAINED_DEGRADATION, ood=True, seq=i),
                self._shift(ShiftLevel.CRITICAL),
            )
        assert later is not None
        self.assertTrue(later.evidence_ready)
        self.assertEqual(later.tier, MaintenanceTier.EMERGENCY_STOP)

    def test_transient_emi_spike_dampened_to_watch(self) -> None:
        dec = self.arbiter.decide(
            self._health(0.75, wind_mps=10.0, kind=ImpulseKind.TRANSIENT_EMI_SPIKE, seq=1),
            self._shift(),
        )
        self.assertEqual(dec.tier, MaintenanceTier.WATCH)
        self.assertTrue(dec.curtailment_deferred)

    def test_hysteresis_requires_consecutive_clean_frames_to_deescalate(self) -> None:
        self.arbiter.decide(self._health(0.70, seq=1), self._shift(ShiftLevel.ALERT))
        self.assertEqual(self.arbiter.current_tier, MaintenanceTier.SCHEDULE_MAINT)
        # Two clean frames hold at SCHEDULE_MAINT; third confirms recovery to NORMAL.
        d1 = self.arbiter.decide(self._health(0.10, seq=2), self._shift(ShiftLevel.NONE))
        d2 = self.arbiter.decide(self._health(0.10, seq=3), self._shift(ShiftLevel.NONE))
        d3 = self.arbiter.decide(self._health(0.10, seq=4), self._shift(ShiftLevel.NONE))
        self.assertEqual(d1.tier, MaintenanceTier.SCHEDULE_MAINT)
        self.assertEqual(d2.tier, MaintenanceTier.SCHEDULE_MAINT)
        self.assertEqual(d3.tier, MaintenanceTier.NORMAL)

    def test_stale_baseline_version_rejected_and_quarantined(self) -> None:
        with self.assertRaises(DecisionError) as ctx:
            self.arbiter.decide(self._health(0.85, version=99, seq=10), self._shift(version=1))
        self.assertEqual(ctx.exception.code, DecisionErrorCode.STALE_BASELINE_VERSION)
        quarantined = self.arbiter.stale_quarantine_records()
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0].received_version, 99)
        self.assertEqual(quarantined[0].source, "health_calibrator")

        with self.assertRaises(DecisionError) as ctx_s:
            self.arbiter.decide(self._health(0.20, version=1, seq=11), self._shift(version=4))
        self.assertEqual(ctx_s.exception.code, DecisionErrorCode.STALE_BASELINE_VERSION)
        self.assertEqual(len(self.arbiter.stale_quarantine_records()), 2)

    def test_baseline_sync_resets_escalated_tier_after_overhaul(self) -> None:
        for i in range(1, 9):
            self.arbiter.decide(
                self._health(0.92, kind=ImpulseKind.SUSTAINED_DEGRADATION, ood=True, seq=i),
                self._shift(ShiftLevel.CRITICAL),
            )
        self.assertEqual(self.arbiter.current_tier, MaintenanceTier.EMERGENCY_STOP)

        v2 = GearboxBaseline(
            turbine_id=self.baseline.turbine_id,
            baseline_id="BL-DEC-V2",
            version=2,
            revision=2,
            calibration_slope=self.baseline.calibration_slope,
            calibration_intercept=self.baseline.calibration_intercept,
            calibration_temperature=self.baseline.calibration_temperature,
            ood_z_threshold=self.baseline.ood_z_threshold,
            regimes=self.baseline.regimes,
        )
        self.assertTrue(self.arbiter.sync_baseline(v2))
        self.assertEqual(self.arbiter.current_tier, MaintenanceTier.NORMAL)
        self.assertEqual(self.arbiter.active_baseline_version, 2)
        # New activation invalidates prior evidence: readiness must be rebuilt.
        self.assertEqual(self.arbiter.samples_since_activation, 0)
        ready, reasons = self.arbiter.evidence_readiness()
        self.assertFalse(ready)
        self.assertIn("ACTIVATION_WARMUP", reasons)


if __name__ == "__main__":
    unittest.main()
