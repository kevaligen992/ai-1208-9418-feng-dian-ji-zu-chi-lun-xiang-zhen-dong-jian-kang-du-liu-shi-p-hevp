> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Wind-Turbine Gearbox Vibration Health Monitor (`turbine_gear_health`)

Online vibration condition-monitoring service for onshore wind-turbine planetary gearboxes. Processes live bearing accelerometer streams with heterogeneous sensor units (`g` and `m/s^2`), operating-regime transitions across wind speed and rotor RPM bands, electromagnetic interference spikes, delayed SCADA frames, and versioned overhaul baselines.

## Capabilities

- **Streaming Intake (`accel_feed`)**: Harmonizes `g` and `m/s^2` readings, handles delayed or out-of-order telemetry within a bounded frame buffer, and tracks `MISSING`, `ZERO_READING`, and `SENSOR_CLIPPED` channel states separately.
- **Online Statistics (`robust_moments`)**: Single-pass streaming location and spread estimator resilient to large sensor DC offsets, flat channels, and batch partitioning.
- **Regime Normalization (`band_scaler`)**: Partitioned normalization per wind/RPM operating regime (`LOW_WIND`, `RATED_WIND`, `HIGH_WIND`) bound to the active gearbox baseline version.
- **Impulse Filtering (`impulse_trimmer`)**: Bounded-memory streaming impulse filter distinguishing single-frame electromagnetic spikes from sustained bearing surface wear.
- **Health Calibration (`health_calibrator`)**: Converts filtered vibration severity into bounded failure-risk probabilities and flags out-of-distribution sensor excursions.
- **Distribution Shift Tracking (`regime_shift`)**: Sliding-window drift detector comparing live regime-normalized vibration histograms against baseline reference profiles.
- **Maintenance Arbitration (`maint_decider`)**: Maps calibrated risk, shift severity, and wind-gust transients into four maintenance tiers (`NORMAL`, `WATCH`, `SCHEDULE_MAINT`, `EMERGENCY_STOP`), with a post-activation readiness gate that caps escalation during evidence warmup.
- **Versioned Persistence (`turbine_vault`)**: SQLite WAL storage for gearbox baselines with optimistic concurrency control, idempotent snapshot recording bound to monotonic activation epochs, rollback audit trails, archive-only pre-overhaul alerts, and self-contained benchmark/fuzz harnesses.

## Quick Start

Requires Python 3.11+ (standard library only).

```bash
# Run unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Run end-to-end sample demonstration
PYTHONPATH=src python3 -m turbine_gear_health.cli demo

# Run throughput & memory benchmark
PYTHONPATH=src python3 -m turbine_gear_health.cli bench --items 1500

# Run long-stream version-switch stress test (P95 <= 3ms, peak memory <= 2MiB)
PYTHONPATH=src python3 -m turbine_gear_health.cli stress --items 2400

# Run adversarial stream robustness checks
PYTHONPATH=src python3 -m turbine_gear_health.cli fuzz

# Start HTTP API server
PYTHONPATH=src python3 -m turbine_gear_health.cli serve --host 0.0.0.0 --port 8000
```

## Docker Deployment

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18317/healthz
curl -fsS http://127.0.0.1:18317/routes
```

## HTTP API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Liveness and SQLite store readiness |
| `GET` | `/routes` | Registered HTTP API route inventory |
| `POST` | `/api/v1/turbines/<id>/vibrations` | Ingest a batch of accelerometer frames and evaluate health |
| `GET` | `/api/v1/turbines/<id>/health` | Retrieve latest active-activation health assessment, evidence readiness, and current/archived snapshot history |
| `GET` | `/api/v1/turbines/<id>/shifts` | Query current sliding-window regime distribution shift alerts |
| `POST` | `/api/v1/baselines` | Publish, update (with revision check), or roll back a turbine baseline |

## Documentation

- [docs/DESIGN.md](docs/DESIGN.md): Subsystem architecture, dataflow, and version propagation model.
- [docs/SPEC.md](docs/SPEC.md): Telemetry frame schemas, error codes, and operational tolerances.
