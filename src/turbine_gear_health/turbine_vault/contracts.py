"""Data contracts for versioned gearbox baselines, snapshots, and harnesses."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any


class VaultErrorCode(str, Enum):
    """Typed storage and concurrency error codes."""

    BASELINE_NOT_FOUND = "BASELINE_NOT_FOUND"
    REVISION_CONFLICT = "REVISION_CONFLICT"
    INVALID_BASELINE = "INVALID_BASELINE"
    ROLLBACK_TARGET_NOT_FOUND = "ROLLBACK_TARGET_NOT_FOUND"
    STORAGE_ERROR = "STORAGE_ERROR"


class VaultError(RuntimeError):
    """Exception raised by TurbineVaultStore operations."""

    def __init__(self, code: VaultErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class RegimeBaselineProfile:
    """Reference center, scale, and normalized histogram for one operating regime."""

    regime: str
    center_mps2: float
    scale_mps2: float
    reference_edges: tuple[float, ...] = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
    reference_hist: tuple[float, ...] = (0.01, 0.03, 0.13, 0.33, 0.33, 0.13, 0.03, 0.01)

    def __post_init__(self) -> None:
        if not self.regime.strip():
            raise VaultError(VaultErrorCode.INVALID_BASELINE, "Regime name cannot be empty")
        if not math.isfinite(self.center_mps2) or not math.isfinite(self.scale_mps2):
            raise VaultError(VaultErrorCode.INVALID_BASELINE, "Regime parameters must be finite")
        if self.scale_mps2 <= 0.0:
            raise VaultError(VaultErrorCode.INVALID_BASELINE, "scale_mps2 must be > 0")
        if len(self.reference_hist) != len(self.reference_edges) + 1:
            raise VaultError(
                VaultErrorCode.INVALID_BASELINE,
                "reference_hist length must equal len(reference_edges) + 1",
            )
        if any(e2 <= e1 for e1, e2 in zip(self.reference_edges, self.reference_edges[1:])):
            raise VaultError(
                VaultErrorCode.INVALID_BASELINE,
                "reference_edges must be strictly increasing",
            )
        if any(v < 0.0 or not math.isfinite(v) for v in self.reference_hist):
            raise VaultError(
                VaultErrorCode.INVALID_BASELINE,
                "reference_hist probabilities must be finite and non-negative",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "center_mps2": self.center_mps2,
            "scale_mps2": self.scale_mps2,
            "reference_edges": list(self.reference_edges),
            "reference_hist": list(self.reference_hist),
        }

    @classmethod
    def from_dict(cls, regime: str, payload: dict[str, Any]) -> RegimeBaselineProfile:
        edges = tuple(float(x) for x in payload.get("reference_edges", (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)))
        hist = tuple(
            float(x)
            for x in payload.get("reference_hist", (0.01, 0.03, 0.13, 0.33, 0.33, 0.13, 0.03, 0.01))
        )
        return cls(
            regime=regime,
            center_mps2=float(payload["center_mps2"]),
            scale_mps2=float(payload["scale_mps2"]),
            reference_edges=edges,
            reference_hist=hist,
        )


@dataclass(frozen=True)
class GearboxBaseline:
    """Versioned turbine gearbox baseline shared across scaling, calibration, and shift modules."""

    turbine_id: str
    baseline_id: str
    version: int
    revision: int
    calibration_slope: float
    calibration_intercept: float
    calibration_temperature: float
    ood_z_threshold: float
    regimes: dict[str, RegimeBaselineProfile]
    notes: str = ""
    created_at_ms: int = 0
    is_active: bool = True

    def __post_init__(self) -> None:
        if not self.turbine_id.strip() or not self.baseline_id.strip():
            raise VaultError(VaultErrorCode.INVALID_BASELINE, "turbine_id and baseline_id required")
        if self.version < 1 or self.revision < 1:
            raise VaultError(VaultErrorCode.INVALID_BASELINE, "version and revision must be >= 1")
        if not math.isfinite(self.calibration_slope) or not math.isfinite(self.calibration_intercept):
            raise VaultError(VaultErrorCode.INVALID_BASELINE, "Calibration parameters must be finite")
        if not math.isfinite(self.calibration_temperature) or self.calibration_temperature <= 0.0:
            raise VaultError(VaultErrorCode.INVALID_BASELINE, "calibration_temperature must be > 0")
        if not math.isfinite(self.ood_z_threshold) or self.ood_z_threshold <= 0.0:
            raise VaultError(VaultErrorCode.INVALID_BASELINE, "ood_z_threshold must be > 0")
        if not self.regimes:
            raise VaultError(VaultErrorCode.INVALID_BASELINE, "At least one operating regime required")

    def to_dict(self) -> dict[str, Any]:
        return {
            "turbine_id": self.turbine_id,
            "baseline_id": self.baseline_id,
            "version": self.version,
            "revision": self.revision,
            "calibration_slope": self.calibration_slope,
            "calibration_intercept": self.calibration_intercept,
            "calibration_temperature": self.calibration_temperature,
            "ood_z_threshold": self.ood_z_threshold,
            "regimes": {k: v.to_dict() for k, v in self.regimes.items()},
            "notes": self.notes,
            "created_at_ms": self.created_at_ms,
            "is_active": self.is_active,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], default_turbine_id: str = "") -> GearboxBaseline:
        turbine_id = str(payload.get("turbine_id") or default_turbine_id).strip()
        raw_regimes = payload.get("regimes")
        if not isinstance(raw_regimes, dict) or not raw_regimes:
            raise VaultError(VaultErrorCode.INVALID_BASELINE, "regimes mapping must be non-empty")
        regimes = {
            str(name): RegimeBaselineProfile.from_dict(str(name), cfg)
            for name, cfg in raw_regimes.items()
        }
        return cls(
            turbine_id=turbine_id,
            baseline_id=str(payload.get("baseline_id", "BL-DEFAULT")),
            version=int(payload.get("version", 1)),
            revision=int(payload.get("revision", 1)),
            calibration_slope=float(payload.get("calibration_slope", 1.15)),
            calibration_intercept=float(payload.get("calibration_intercept", -2.4)),
            calibration_temperature=float(payload.get("calibration_temperature", 1.0)),
            ood_z_threshold=float(payload.get("ood_z_threshold", 6.0)),
            regimes=regimes,
            notes=str(payload.get("notes", "")),
            created_at_ms=int(payload.get("created_at_ms", 0)),
            is_active=bool(payload.get("is_active", True)),
        )


@dataclass(frozen=True)
class InspectionSnapshot:
    """Idempotent persisted health evaluation snapshot tied to a baseline activation."""

    snapshot_id: str
    turbine_id: str
    baseline_version: int
    idempotency_key: str | None
    ts_ms: int
    regime: str
    health_score: float
    failure_risk: float
    maint_tier: str
    shift_level: str
    ood_flag: bool
    is_superseded: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    # Monotonic activation identifier (baseline revision at activation time).
    # Snapshots are queryable as active only while their activation remains the
    # current one; snapshots from earlier overhauls stay archive-only forever,
    # even when a rollback restores the same baseline *version*.
    activation_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "turbine_id": self.turbine_id,
            "baseline_version": self.baseline_version,
            "idempotency_key": self.idempotency_key,
            "ts_ms": self.ts_ms,
            "regime": self.regime,
            "health_score": self.health_score,
            "failure_risk": self.failure_risk,
            "maint_tier": self.maint_tier,
            "shift_level": self.shift_level,
            "ood_flag": self.ood_flag,
            "is_superseded": self.is_superseded,
            "details": self.details,
            "activation_id": self.activation_id,
        }


@dataclass(frozen=True)
class AuditRecord:
    """Immutable audit log entry for baseline publish and rollback events."""

    audit_id: int
    turbine_id: str
    action: str
    from_version: int | None
    to_version: int
    revision: int
    actor: str
    reason: str
    ts_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "turbine_id": self.turbine_id,
            "action": self.action,
            "from_version": self.from_version,
            "to_version": self.to_version,
            "revision": self.revision,
            "actor": self.actor,
            "reason": self.reason,
            "ts_ms": self.ts_ms,
        }


@dataclass(frozen=True)
class BenchReport:
    """Throughput, latency percentile, and memory profile summary."""

    items_processed: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    peak_memory_bytes: int
    current_memory_bytes: int
    memory_per_item_bytes: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "items_processed": self.items_processed,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p50_ms": round(self.p50_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "p99_ms": round(self.p99_ms, 4),
            "peak_memory_bytes": self.peak_memory_bytes,
            "current_memory_bytes": self.current_memory_bytes,
            "memory_per_item_bytes": round(self.memory_per_item_bytes, 2),
        }


@dataclass(frozen=True)
class FuzzReport:
    """Adversarial invariant verification report across randomized stream perturbations."""

    seed: int
    total_cases: int
    passed_cases: int
    failed_cases: int
    quarantine_events: int
    error_codes_observed: tuple[str, ...]
    invariants_verified: dict[str, bool]
    sample_failures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "failed_cases": self.failed_cases,
            "quarantine_events": self.quarantine_events,
            "error_codes_observed": list(self.error_codes_observed),
            "invariants_verified": dict(self.invariants_verified),
            "sample_failures": list(self.sample_failures),
        }
