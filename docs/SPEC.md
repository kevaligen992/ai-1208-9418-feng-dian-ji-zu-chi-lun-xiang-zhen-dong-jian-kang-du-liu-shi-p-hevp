# Telemetry Contracts and Service Specification

## 1. Input Vibration Frame Contract

Each telemetry record accepted by `POST /api/v1/turbines/<id>/vibrations` or `accel_feed` conforms to the following fields:

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `seq` | `int` | Yes | Monotonic SCADA frame sequence identifier |
| `ts_ms` | `int` | Yes | Acquisition timestamp in Unix milliseconds |
| `value` | `float \| null` | Conditional | Raw acceleration amplitude; `null` when status is `MISSING` |
| `unit` | `str` | Yes | `"g"` or `"m/s^2"` (aliases `"mps2"`, `"m/s2"` accepted) |
| `wind_mps` | `float` | Yes | Nacelle anemometer wind speed in meters per second |
| `rpm` | `float` | Yes | Rotor shaft speed in revolutions per minute |
| `status` | `str` | Optional | `"OK"`, `"MISSING"`, `"ZERO_READING"`, or `"SENSOR_CLIPPED"` |

### Channel State Semantics

- **`OK`**: Valid finite reading within transducer dynamic range.
- **`ZERO_READING`**: Explicit `0.0` measurement during idling or cut-out; retained in telemetry accounting without being confused with dropped frames.
- **`MISSING`**: Telemetry dropout or non-finite sample (`null`, `NaN`, `Inf`); excluded from moment accumulation and recorded in channel quality counters.
- **`SENSOR_CLIPPED`**: Transducer output saturated beyond hardware rail limits (`|value| >= clip_limit_mps2`); isolated from normal baseline statistics and flagged for diagnostics.

## 2. Operating Regimes

| Regime | Wind Speed Band (m/s) | Typical Rotor RPM |
| --- | --- | --- |
| `LOW_WIND` | `< 7.5` | `6.0 - 11.5` |
| `RATED_WIND` | `7.5 - 13.5` | `11.5 - 16.5` |
| `HIGH_WIND` | `> 13.5` | `16.5 - 20.5` |

Frames are assigned deterministically to one regime based on nacelle wind speed and rotor speed. Regime statistics remain partitioned so low-wind noise floors never bias high-wind thresholds.

## 3. Maintenance Tiers

| Tier | Operational Meaning |
| --- | --- |
| `NORMAL` | Vibration profile within baseline expectations; routine SCADA polling continues. |
| `WATCH` | Elevated localized energy or moderate distribution shift; increase inspection cadence. |
| `SCHEDULE_MAINT` | Sustained vibration elevation or persistent drift; schedule borescope and bearing check. |
| `EMERGENCY_STOP` | Confirmed severe vibration hazard or critical sustained overload; initiate protective curtailment. |

Transient wind gusts accompanied by brief energy surges are held in confirmation hysteresis before escalating to curtailment, whereas confirmed multi-frame severe mechanical anomalies escalate immediately.

## 4. Baseline Payload Contract

`POST /api/v1/baselines` supports two actions (`publish` and `rollback`):

- **`publish`**: Creates or updates a turbine's active gearbox baseline. Updating an existing baseline requires matching `expected_revision`; mismatch returns HTTP `409 Conflict` with error code `REVISION_CONFLICT`.
- **`rollback`**: Restores a previously persisted `target_version` as the active baseline and creates a new audit revision. A rollback opens a *new activation*: snapshots produced under any earlier activation (including the original commissioning of `target_version`) stay archived and query-only, and never re-enter the active view. In-memory windows reset and the maintenance decision enters evidence warmup until enough fresh post-rollback readings accumulate.

## 4a. Activation Epoch and Evidence Readiness

Each publish or rollback increments the monotonic head revision and assigns it as the
`activation_id`. All artifacts of an evaluation — scaled frame, calibrated health,
shift alert, maintenance decision, and persisted snapshot — carry the same
`activation_id`, and active health queries return only snapshots matching the current
head activation.

While fewer than the configured warmup threshold of fresh readings exist, the health
payload reports `readiness.evidence_ready = false` together with machine-readable
`warmup_reasons`, and maintenance escalation is capped below `EMERGENCY_STOP`. This
guarantees a trustworthy tier across version changes: stale scores from a superseded
activation are never reused, and thin post-activation evidence is flagged rather than
silently trusted.

## 5. Error Codes

| Code | HTTP Status | Meaning |
| --- | --- | --- |
| `INVALID_FRAME` | `400` | Malformed payload, unsupported unit, or invalid timestamp |
| `BUFFER_OVERFLOW` | `422` | Late frame evicted due to bounded buffer capacity |
| `BASELINE_NOT_FOUND` | `404` | No active baseline registered for requested turbine |
| `REVISION_CONFLICT` | `409` | Optimistic lock mismatch on baseline update or rollback |
| `STALE_BASELINE_VERSION` | `409` | Health score or shift alert does not match active baseline version |
| `INTERNAL_ERROR` | `500` | Unexpected server-side fault |
