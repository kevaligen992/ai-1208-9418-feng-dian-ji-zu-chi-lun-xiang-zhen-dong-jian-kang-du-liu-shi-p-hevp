"""Streaming intake processor for heterogeneous, out-of-order accelerometer feeds."""

from __future__ import annotations

from collections import deque
import heapq
import math
from typing import Iterable

from .contracts import (
    AccelUnit,
    ChannelState,
    FeedConfig,
    FeedError,
    FeedErrorCode,
    FeedMetrics,
    NormalizedAccelFrame,
    QuarantinedFrame,
    RawAccelFrame,
    normalize_unit,
)


class AccelFeedProcessor:
    """Harmonizes sensor units, tri-state missingness, and out-of-order SCADA frames."""

    def __init__(self, config: FeedConfig | None = None) -> None:
        self._config = config or FeedConfig()
        self._heap: list[tuple[int, int, int, NormalizedAccelFrame]] = []
        self._arrival_order: int = 0
        self._max_seen_ts_ms: int = 0
        self._watermark_ms: int = 0
        self._last_emitted_ts_ms: int = 0
        self._last_emitted_seq: int = -1
        self._has_emitted: bool = False
        self._seen_keys: set[tuple[str, int, int]] = set()
        self._seen_order: deque[tuple[str, int, int]] = deque()
        self._seen_capacity: int = max(128, self._config.max_buffer_frames * 4)
        self._quarantine: deque[QuarantinedFrame] = deque(
            maxlen=self._config.max_quarantine_records
        )
        self._metrics = FeedMetrics()

    @property
    def config(self) -> FeedConfig:
        return self._config

    def reset(self) -> None:
        """Clear reorder buffers and counters without reallocating configuration."""
        self._heap.clear()
        self._arrival_order = 0
        self._max_seen_ts_ms = 0
        self._watermark_ms = 0
        self._last_emitted_ts_ms = 0
        self._last_emitted_seq = -1
        self._has_emitted = False
        self._seen_keys.clear()
        self._seen_order.clear()
        self._quarantine.clear()
        self._metrics = FeedMetrics()

    def _validate_frame(self, frame: RawAccelFrame) -> AccelUnit:
        if not frame.turbine_id or not frame.turbine_id.strip():
            raise FeedError(FeedErrorCode.INVALID_FRAME, "turbine_id must be non-empty")
        if frame.ts_ms <= 0:
            raise FeedError(
                FeedErrorCode.INVALID_TIMESTAMP,
                f"Timestamp must be positive Unix ms, got {frame.ts_ms}",
            )
        if frame.seq < 0:
            raise FeedError(
                FeedErrorCode.INVALID_FRAME,
                f"Sequence number must be non-negative, got {frame.seq}",
            )
        if not math.isfinite(frame.wind_mps) or frame.wind_mps < 0.0:
            raise FeedError(
                FeedErrorCode.INVALID_FRAME,
                f"wind_mps must be finite and >= 0, got {frame.wind_mps}",
            )
        if not math.isfinite(frame.rpm) or frame.rpm < 0.0:
            raise FeedError(
                FeedErrorCode.INVALID_FRAME,
                f"rpm must be finite and >= 0, got {frame.rpm}",
            )
        return normalize_unit(frame.unit)

    def _convert_and_classify(
        self, frame: RawAccelFrame, unit: AccelUnit
    ) -> tuple[float | None, ChannelState]:
        explicit_status = (frame.status or "").strip().upper()
        if explicit_status and explicit_status not in {
            ChannelState.OK.value,
            ChannelState.MISSING.value,
            ChannelState.ZERO_READING.value,
            ChannelState.SENSOR_CLIPPED.value,
        }:
            raise FeedError(
                FeedErrorCode.INVALID_FRAME,
                f"Unknown channel status: {explicit_status!r}",
            )

        if explicit_status == ChannelState.MISSING.value:
            return None, ChannelState.MISSING

        if frame.value is None or not math.isfinite(frame.value):
            return None, ChannelState.MISSING

        converted = (
            frame.value * self._config.gravity_mps2
            if unit == AccelUnit.G
            else frame.value
        )

        if explicit_status == ChannelState.SENSOR_CLIPPED.value:
            clipped_val = math.copysign(
                max(abs(converted), self._config.clip_limit_mps2),
                converted if converted != 0.0 else 1.0,
            )
            return clipped_val, ChannelState.SENSOR_CLIPPED

        if abs(converted) >= self._config.clip_limit_mps2:
            return converted, ChannelState.SENSOR_CLIPPED

        if (
            explicit_status == ChannelState.ZERO_READING.value
            or abs(converted) <= self._config.zero_epsilon
        ):
            return 0.0, ChannelState.ZERO_READING

        return converted, ChannelState.OK

    def _record_state_counter(self, state: ChannelState) -> None:
        if state == ChannelState.OK:
            self._metrics.ok_count += 1
        elif state == ChannelState.MISSING:
            self._metrics.missing_count += 1
        elif state == ChannelState.ZERO_READING:
            self._metrics.zero_reading_count += 1
        elif state == ChannelState.SENSOR_CLIPPED:
            self._metrics.clipped_count += 1

    def _remember_key(self, key: tuple[str, int, int]) -> bool:
        if key in self._seen_keys:
            self._metrics.duplicate_seq_count += 1
            return False
        self._seen_keys.add(key)
        self._seen_order.append(key)
        while len(self._seen_order) > self._seen_capacity:
            expired = self._seen_order.popleft()
            self._seen_keys.discard(expired)
        return True

    def _quarantine_frame(
        self, turbine_id: str, seq: int, ts_ms: int, code: FeedErrorCode, reason: str
    ) -> None:
        self._quarantine.append(
            QuarantinedFrame(
                turbine_id=turbine_id,
                seq=seq,
                ts_ms=ts_ms,
                code=code,
                reason=reason,
            )
        )

    def _evict_if_full(self) -> None:
        while len(self._heap) >= self._config.max_buffer_frames:
            _, _, _, evicted = heapq.heappop(self._heap)
            self._metrics.evicted_overflow_count += 1
            self._quarantine_frame(
                turbine_id=evicted.turbine_id,
                seq=evicted.seq,
                ts_ms=evicted.ts_ms,
                code=FeedErrorCode.BUFFER_OVERFLOW,
                reason=(
                    f"Buffer capacity {self._config.max_buffer_frames} exceeded; "
                    f"evicted frame seq={evicted.seq}"
                ),
            )

    def _emit_ready(self) -> list[NormalizedAccelFrame]:
        emitted: list[NormalizedAccelFrame] = []
        while self._heap and self._heap[0][0] <= self._watermark_ms:
            _, _, _, item = heapq.heappop(self._heap)
            was_reordered = False
            if self._has_emitted and (
                item.ts_ms < self._last_emitted_ts_ms
                or (item.ts_ms == self._last_emitted_ts_ms and item.seq < self._last_emitted_seq)
            ):
                was_reordered = True
            if item.was_reordered or was_reordered:
                item = NormalizedAccelFrame(
                    turbine_id=item.turbine_id,
                    seq=item.seq,
                    ts_ms=item.ts_ms,
                    accel_mps2=item.accel_mps2,
                    original_unit=item.original_unit,
                    wind_mps=item.wind_mps,
                    rpm=item.rpm,
                    state=item.state,
                    is_late=item.is_late,
                    was_reordered=True,
                )
            self._has_emitted = True
            if item.ts_ms >= self._last_emitted_ts_ms:
                self._last_emitted_ts_ms = item.ts_ms
                self._last_emitted_seq = item.seq
            self._metrics.emitted_total += 1
            self._metrics.last_emitted_ts_ms = self._last_emitted_ts_ms
            emitted.append(item)
        self._metrics.buffered_count = len(self._heap)
        return emitted

    def ingest(self, frame: RawAccelFrame) -> list[NormalizedAccelFrame]:
        """Ingest one raw telemetry frame and return any watermark-ready ordered frames."""
        unit = self._validate_frame(frame)
        self._metrics.ingested_total += 1

        dedup_key = (frame.turbine_id, frame.ts_ms, frame.seq)
        if not self._remember_key(dedup_key):
            return []

        accel_mps2, state = self._convert_and_classify(frame, unit)
        self._record_state_counter(state)

        is_late = False
        was_reordered = False
        if frame.ts_ms > self._max_seen_ts_ms:
            self._max_seen_ts_ms = frame.ts_ms
            self._watermark_ms = max(0, self._max_seen_ts_ms - self._config.watermark_delay_ms)
            self._metrics.watermark_ms = self._watermark_ms
        elif frame.ts_ms < self._max_seen_ts_ms:
            was_reordered = True
            if self._has_emitted and frame.ts_ms < self._last_emitted_ts_ms:
                is_late = True
                if frame.ts_ms < self._watermark_ms:
                    self._metrics.dropped_late_count += 1
                    self._quarantine_frame(
                        turbine_id=frame.turbine_id,
                        seq=frame.seq,
                        ts_ms=frame.ts_ms,
                        code=FeedErrorCode.LATE_FRAME_DROPPED,
                        reason=(
                            f"Frame ts_ms={frame.ts_ms} trails watermark "
                            f"{self._watermark_ms}"
                        ),
                    )
                    self._metrics.buffered_count = len(self._heap)
                    return []
            self._metrics.late_reordered_count += 1

        normalized = NormalizedAccelFrame(
            turbine_id=frame.turbine_id,
            seq=frame.seq,
            ts_ms=frame.ts_ms,
            accel_mps2=accel_mps2,
            original_unit=unit,
            wind_mps=frame.wind_mps,
            rpm=frame.rpm,
            state=state,
            is_late=is_late,
            was_reordered=was_reordered,
        )

        self._evict_if_full()
        self._arrival_order += 1
        heapq.heappush(self._heap, (normalized.ts_ms, normalized.seq, self._arrival_order, normalized))
        return self._emit_ready()

    def ingest_batch(self, frames: Iterable[RawAccelFrame]) -> list[NormalizedAccelFrame]:
        """Ingest a sequence of raw frames and return all watermark-ready frames."""
        ready: list[NormalizedAccelFrame] = []
        for frame in frames:
            ready.extend(self.ingest(frame))
        return ready

    def flush(self) -> list[NormalizedAccelFrame]:
        """Drain all remaining buffered frames in strictly ordered (ts_ms, seq) sequence."""
        drained: list[NormalizedAccelFrame] = []
        while self._heap:
            _, _, _, item = heapq.heappop(self._heap)
            self._has_emitted = True
            if item.ts_ms >= self._last_emitted_ts_ms:
                self._last_emitted_ts_ms = item.ts_ms
                self._last_emitted_seq = item.seq
            self._metrics.emitted_total += 1
            self._metrics.last_emitted_ts_ms = self._last_emitted_ts_ms
            drained.append(item)
        self._metrics.buffered_count = 0
        return drained

    def metrics_snapshot(self) -> FeedMetrics:
        """Return a copy of current intake metrics."""
        return FeedMetrics(
            ingested_total=self._metrics.ingested_total,
            emitted_total=self._metrics.emitted_total,
            ok_count=self._metrics.ok_count,
            missing_count=self._metrics.missing_count,
            zero_reading_count=self._metrics.zero_reading_count,
            clipped_count=self._metrics.clipped_count,
            late_reordered_count=self._metrics.late_reordered_count,
            dropped_late_count=self._metrics.dropped_late_count,
            evicted_overflow_count=self._metrics.evicted_overflow_count,
            duplicate_seq_count=self._metrics.duplicate_seq_count,
            watermark_ms=self._watermark_ms,
            buffered_count=len(self._heap),
            last_emitted_ts_ms=self._last_emitted_ts_ms,
        )

    def quarantined_events(self) -> list[QuarantinedFrame]:
        """Return recent quarantined late/overflow records."""
        return list(self._quarantine)
