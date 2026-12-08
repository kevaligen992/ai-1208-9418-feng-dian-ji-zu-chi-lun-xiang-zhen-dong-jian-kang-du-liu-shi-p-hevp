"""Bounded-memory Huber impulse suppressor distinguishing EMI spikes from bearing wear."""

from __future__ import annotations

from collections import deque
import math

from turbine_gear_health.accel_feed.contracts import ChannelState
from turbine_gear_health.robust_moments.service import OnlineMomentAccumulator

from .contracts import (
    ImpulseKind,
    TrimmedReading,
    TrimmerConfig,
    TrimmerError,
    TrimmerErrorCode,
    TrimmerStats,
)


class StreamingImpulseTrimmer:
    """Separates transient electromagnetic impulses from sustained bearing degradation."""

    def __init__(self, config: TrimmerConfig | None = None) -> None:
        self._config = config or TrimmerConfig()
        self._window: deque[float] = deque(maxlen=self._config.window_size)
        self._consecutive_elevated: int = 0
        self._processed_total: int = 0
        self._transient_spikes: int = 0
        self._sustained_events: int = 0
        self._clipped_events: int = 0
        self._max_window_len: int = 0

    @property
    def config(self) -> TrimmerConfig:
        return self._config

    @property
    def window_length(self) -> int:
        return len(self._window)

    def reset(self) -> None:
        """Reset sliding reference window and persistence counters."""
        self._window.clear()
        self._consecutive_elevated = 0
        self._processed_total = 0
        self._transient_spikes = 0
        self._sustained_events = 0
        self._clipped_events = 0
        self._max_window_len = 0

    @staticmethod
    def _sorted_median(sorted_vals: list[float]) -> float:
        n = len(sorted_vals)
        if n == 0:
            return 0.0
        mid = n // 2
        if n % 2 == 1:
            return sorted_vals[mid]
        return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])

    def _estimate_huber_location_scale(self) -> tuple[float, float]:
        """Estimate robust center and scale over the bounded window via Huber IRLS."""
        vals = list(self._window)
        if not vals:
            return 0.0, 1.0
        if len(vals) == 1:
            return vals[0], 1.0

        sorted_vals = sorted(vals)
        median = self._sorted_median(sorted_vals)
        abs_devs = sorted(abs(v - median) for v in sorted_vals)
        mad = 1.4826 * self._sorted_median(abs_devs)

        if mad <= self._config.min_scale_floor:
            acc = OnlineMomentAccumulator()
            acc.update_many(vals)
            snap = acc.snapshot()
            scale = snap.std if snap.std > self._config.min_scale_floor else self._config.min_scale_floor
        else:
            scale = mad

        # Refine location using bounded-iteration Huber IRLS so clean shifts converge smoothly.
        center = median
        delta_abs = self._config.huber_delta * scale
        for _ in range(self._config.huber_iterations):
            num = 0.0
            den = 0.0
            for v in vals:
                r = abs(v - center)
                w = 1.0 if r <= delta_abs else (delta_abs / max(r, self._config.min_scale_floor))
                num += w * v
                den += w
            if den <= 0.0:
                break
            next_center = num / den
            if abs(next_center - center) <= 1e-9 * max(1.0, abs(center)):
                center = next_center
                break
            center = next_center

        # Recompute robust scale around converged Huber location.
        final_devs = sorted(abs(v - center) for v in vals)
        final_mad = 1.4826 * self._sorted_median(final_devs)
        if final_mad > self._config.min_scale_floor:
            scale = final_mad
        return center, max(scale, self._config.min_scale_floor)

    def process(
        self,
        value: float,
        turbine_id: str = "WTG",
        seq: int = 0,
        ts_ms: int = 0,
        channel_state: str = ChannelState.OK.value,
    ) -> TrimmedReading:
        """Filter one normalized or raw vibration sample within bounded rolling memory."""
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise TrimmerError(
                TrimmerErrorCode.NON_FINITE_INPUT,
                f"Impulse trimmer requires finite value, got {value!r}",
            )
        val = float(value)
        self._processed_total += 1

        # Handle hardware rail saturation without corrupting rolling baseline state.
        if channel_state == ChannelState.SENSOR_CLIPPED.value:
            self._clipped_events += 1
            center, scale = self._estimate_huber_location_scale()
            residual_z = (val - center) / scale if self._window else 0.0
            clamped = center + math.copysign(
                self._config.huber_delta * scale,
                val - center if val != center else 1.0,
            )
            return TrimmedReading(
                turbine_id=turbine_id,
                seq=seq,
                ts_ms=ts_ms,
                raw_value=val,
                trimmed_value=clamped,
                robust_center=center,
                robust_scale=scale,
                residual_z=residual_z,
                huber_weight=0.0,
                kind=ImpulseKind.CLIPPED_SATURATION,
                consecutive_elevated=self._consecutive_elevated,
                is_suppressed=True,
                window_fill=len(self._window),
            )

        # Warmup phase: bootstrap rolling baseline before applying spike rejection.
        if len(self._window) < 5:
            self._window.append(val)
            self._max_window_len = max(self._max_window_len, len(self._window))
            center, scale = self._estimate_huber_location_scale()
            return TrimmedReading(
                turbine_id=turbine_id,
                seq=seq,
                ts_ms=ts_ms,
                raw_value=val,
                trimmed_value=val,
                robust_center=center,
                robust_scale=scale,
                residual_z=0.0,
                huber_weight=1.0,
                kind=ImpulseKind.CLEAN,
                consecutive_elevated=0,
                is_suppressed=False,
                window_fill=len(self._window),
            )

        center, scale = self._estimate_huber_location_scale()
        # Guard against flat channels where all window values are identical.
        effective_scale = max(scale, 0.25 if scale <= self._config.min_scale_floor * 10 else scale)
        diff = val - center
        residual_z = diff / effective_scale
        abs_z = abs(residual_z)

        if abs_z >= self._config.sustained_z_threshold:
            self._consecutive_elevated += 1
        else:
            self._consecutive_elevated = 0

        if self._consecutive_elevated >= self._config.sustained_confirm_count:
            # Confirmed sustained bearing degradation: pass energy through so alarms trigger.
            self._sustained_events += 1
            # Blend slowly into rolling buffer to avoid losing track of elevated regime floor.
            blend_val = center + 0.35 * diff
            self._window.append(blend_val)
            self._max_window_len = max(self._max_window_len, len(self._window))
            return TrimmedReading(
                turbine_id=turbine_id,
                seq=seq,
                ts_ms=ts_ms,
                raw_value=val,
                trimmed_value=val,
                robust_center=center,
                robust_scale=effective_scale,
                residual_z=residual_z,
                huber_weight=1.0,
                kind=ImpulseKind.SUSTAINED_DEGRADATION,
                consecutive_elevated=self._consecutive_elevated,
                is_suppressed=False,
                window_fill=len(self._window),
            )

        if abs_z >= self._config.spike_ratio_threshold:
            # Isolated electromagnetic spike: Huber-winsorize and shield rolling window.
            self._transient_spikes += 1
            huber_w = self._config.huber_delta / abs_z
            trimmed = center + math.copysign(self._config.huber_delta * effective_scale, diff)
            return TrimmedReading(
                turbine_id=turbine_id,
                seq=seq,
                ts_ms=ts_ms,
                raw_value=val,
                trimmed_value=trimmed,
                robust_center=center,
                robust_scale=effective_scale,
                residual_z=residual_z,
                huber_weight=huber_w,
                kind=ImpulseKind.TRANSIENT_EMI_SPIKE,
                consecutive_elevated=self._consecutive_elevated,
                is_suppressed=True,
                window_fill=len(self._window),
            )

        # Clean or mildly elevated sample within nominal envelope.
        if abs_z > self._config.huber_delta:
            huber_w = self._config.huber_delta / abs_z
            trimmed = center + math.copysign(self._config.huber_delta * effective_scale, diff)
        else:
            huber_w = 1.0
            trimmed = val
        self._window.append(trimmed)
        self._max_window_len = max(self._max_window_len, len(self._window))
        return TrimmedReading(
            turbine_id=turbine_id,
            seq=seq,
            ts_ms=ts_ms,
            raw_value=val,
            trimmed_value=trimmed,
            robust_center=center,
            robust_scale=effective_scale,
            residual_z=residual_z,
            huber_weight=huber_w,
            kind=ImpulseKind.CLEAN,
            consecutive_elevated=self._consecutive_elevated,
            is_suppressed=False,
            window_fill=len(self._window),
        )

    def stats_snapshot(self) -> TrimmerStats:
        return TrimmerStats(
            processed_total=self._processed_total,
            transient_spikes_suppressed=self._transient_spikes,
            sustained_events_detected=self._sustained_events,
            clipped_events=self._clipped_events,
            max_observed_window_len=self._max_window_len,
            current_consecutive_elevated=self._consecutive_elevated,
        )
