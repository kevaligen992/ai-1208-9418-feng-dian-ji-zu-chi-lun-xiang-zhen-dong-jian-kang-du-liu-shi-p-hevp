# Gearbox Vibration Monitoring Design

## 1. Operational Context

Onshore multi-megawatt wind turbines transmit rotor torque through a three-stage planetary and helical gearbox. Piezoelectric accelerometers mounted on the high-speed stage and planetary carrier stream vibration telemetry through nacelle SCADA gateways. Field telemetry exhibits four recurring characteristics that dictate our processing architecture:

1. **Heterogeneous transducer configurations**: Replacement sensors installed during field maintenance may emit readings in standard gravity (`g`) while legacy channels emit `m/s^2`.
2. **Operating-regime dependence**: Gearbox vibration energy varies significantly between cut-in wind speeds, rated output, and high-wind pitch-regulated operation.
3. **Electromagnetic and switching transients**: Converter switching, lightning arrestor discharges, and generator breaker operations inject brief, extreme amplitude spikes that do not represent mechanical bearing spalling.
4. **Overhaul lifecycle resets**: After bearing replacement or shaft laser realignment, the turbine requires a new baseline profile. Scores computed against a superseded baseline must never contaminate post-overhaul maintenance decisions.

## 2. Subsystem Architecture

The package `turbine_gear_health` is structured into eight physically isolated sub-packages connected in a strict directed acyclic graph, coordinated by `runtime.py`:

```
accel_feed --------+--> band_scaler ----+--> health_calibrator --+
                   |                    |                        |
robust_moments ----+--> impulse_trimmer-+                        +--> maint_decider
                   |                    |                        |
turbine_vault -----+--------------------+--> regime_shift -------+
```

- **`accel_feed`**: Accepts raw SCADA vibration frames, converts units into canonical `m/s^2`, distinguishes valid zero readings from missing telemetry and clipped sensor rails, and reorders late-arriving frames inside a fixed-capacity watermark buffer.
- **`robust_moments`**: Maintains streaming first and second-order moments as well as bounded-memory robust spread summaries across arbitrarily chunked streams.
- **`band_scaler`**: Assigns each valid frame to its wind/RPM operating regime and computes regime-relative vibration scores using the active baseline parameters without mixing statistics across regimes.
- **`impulse_trimmer`**: Filters single-frame electromagnetic transients using bounded rolling state while tracking consecutive high-energy frames to preserve genuine progressive bearing degradation.
- **`health_calibrator`**: Maps trimmed vibration severity and persistence indicators into failure-risk probabilities in `[0, 1]` and flags out-of-distribution vibration patterns.
- **`regime_shift`**: Evaluates sliding-window distribution drift for each operating regime against the active baseline histogram and emits graded drift levels (`NONE`, `WATCH`, `ALERT`, `CRITICAL`).
- **`maint_decider`**: Combines calibrated failure risk, sustained wear confirmation, drift severity, and gust conditions to assign a maintenance tier (`NORMAL`, `WATCH`, `SCHEDULE_MAINT`, `EMERGENCY_STOP`).
- **`turbine_vault`**: Persists versioned gearbox baselines, inspection snapshots, and audit logs in SQLite WAL mode with optimistic revision checks and idempotent writes, and provides built-in `bench` and `fuzz` verification runners.

## 3. Baseline Version Propagation

Baseline lifecycle changes are coordinated across multiple subsystems:

1. Operators publish or roll back a gearbox baseline via `turbine_vault`, incrementing the monotonic baseline version and revision number.
2. `band_scaler`, `health_calibrator`, and `regime_shift` bind their active state to the published baseline version and reset window buffers when a version change occurs.
3. `maint_decider` verifies that incoming calibrated health scores and shift alerts share the active baseline version; records carrying a stale version are rejected and quarantined instead of triggering maintenance state transitions.
4. `turbine_vault` marks historical inspection snapshots belonging to superseded baselines so post-overhaul queries return only current-generation evaluations unless historical audit views are explicitly requested.

## 4. Persistence & Concurrency Model

- SQLite operates with `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `PRAGMA busy_timeout=5000`.
- Baseline updates require the caller to supply the expected `revision`; concurrent stale updates fail cleanly with a revision conflict error.
- Snapshot persistence accepts an optional `idempotency_key` so SCADA gateway retries do not duplicate health records.
- The HTTP service uses `ThreadingHTTPServer` with per-turbine locking around in-memory streaming state and thread-safe SQLite access.
