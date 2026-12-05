"""Post-capture stream integrity checks; never run inside audio callbacks."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .audio_backend import AudioBlock, CaptureDiagnostics, PlaybackDiagnostics


@dataclass(frozen=True)
class StreamMonitorConfig:
    sample_rate: int
    expected_frames: int | None = None
    max_timestamp_error_samples: float = 2.0
    clipping_threshold: float = 0.9999
    max_clipping_fraction: float = 0.0
    max_callback_gap_s: float | None = None

    def validate(self) -> None:
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int):
            raise ValueError("sample_rate must be an integer")
        if self.sample_rate < 8_000:
            raise ValueError("sample_rate must be at least 8000 Hz")
        if self.expected_frames is not None:
            if (isinstance(self.expected_frames, bool)
                    or not isinstance(self.expected_frames, int)
                    or self.expected_frames < 1):
                raise ValueError("expected_frames must be a positive integer or None")
        numeric = (
            ("max_timestamp_error_samples", self.max_timestamp_error_samples),
            ("clipping_threshold", self.clipping_threshold),
            ("max_clipping_fraction", self.max_clipping_fraction),
        )
        for name, value in numeric:
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))):
                raise ValueError(f"{name} must be a finite real number")
        if self.max_timestamp_error_samples < 0:
            raise ValueError("max_timestamp_error_samples must be non-negative")
        if not (0 < self.clipping_threshold <= 1):
            raise ValueError("clipping_threshold must be in (0, 1]")
        if not (0 <= self.max_clipping_fraction <= 1):
            raise ValueError("max_clipping_fraction must be in [0, 1]")
        if self.max_callback_gap_s is not None:
            if (isinstance(self.max_callback_gap_s, bool)
                    or not isinstance(self.max_callback_gap_s, (int, float))
                    or not math.isfinite(float(self.max_callback_gap_s))
                    or self.max_callback_gap_s <= 0):
                raise ValueError("max_callback_gap_s must be a positive real number or None")


@dataclass(frozen=True)
class StreamIntegrityReport:
    accepted: bool
    reasons: tuple[str, ...]
    block_count: int
    total_frames: int
    duration_s: float
    channel_count: int | None
    peak: float
    clipping_fraction: float
    nonfinite_sample_count: int
    max_timestamp_error_samples: float
    max_callback_gap_s: float
    input_overflows: int
    dropped_blocks: int
    output_underflows: int
    playback_completed: bool | None


class CaptureStreamMonitor:
    """Accumulate capture blocks and assess timestamp/sample continuity."""

    def __init__(self, config: StreamMonitorConfig) -> None:
        config.validate()
        self.config = config
        self._block_count = 0
        self._frames = 0
        self._channels: int | None = None
        self._peak = 0.0
        self._clipped = 0
        self._finite_samples = 0
        self._nonfinite = 0
        self._max_timestamp_error = 0.0
        self._max_callback_gap = 0.0
        self._reasons: list[str] = []
        self._previous_adc: float | None = None
        self._previous_callback: float | None = None
        self._previous_frames: int | None = None
        self._finalized = False

    def add_block(self, block: AudioBlock) -> None:
        if self._finalized:
            raise RuntimeError("cannot add blocks after stream monitor finalization")
        samples = block.samples
        if samples.ndim != 2 or samples.dtype != np.float32:
            self._reasons.append("capture block has an invalid shape or dtype")
            return
        if self._channels is None:
            self._channels = int(samples.shape[1])
        elif samples.shape[1] != self._channels:
            self._reasons.append("capture channel count changed during the stream")

        frame_count = int(samples.shape[0])
        if frame_count < 1:
            self._reasons.append("capture contains an empty block")
            return

        finite_mask = np.isfinite(samples)
        finite_count = int(np.count_nonzero(finite_mask))
        nonfinite_count = int(samples.size - finite_count)
        self._nonfinite += nonfinite_count
        self._finite_samples += finite_count
        if nonfinite_count:
            self._reasons.append("capture contains non-finite samples")
        if finite_count:
            finite_values = samples[finite_mask]
            block_peak = float(np.max(np.abs(finite_values)))
            self._peak = max(self._peak, block_peak)
            self._clipped += int(np.count_nonzero(np.abs(finite_values) >= self.config.clipping_threshold))

        adc = float(block.adc_time_s)
        callback_time = float(block.callback_time_s)
        if not math.isfinite(adc) or not math.isfinite(callback_time):
            self._reasons.append("capture contains non-finite timestamps")
        else:
            if self._previous_adc is not None and self._previous_frames is not None:
                expected_delta = self._previous_frames / self.config.sample_rate
                actual_delta = adc - self._previous_adc
                error_samples = abs(actual_delta - expected_delta) * self.config.sample_rate
                self._max_timestamp_error = max(self._max_timestamp_error, error_samples)
                if actual_delta <= 0 or error_samples > self.config.max_timestamp_error_samples:
                    self._reasons.append("ADC timestamp discontinuity or missing capture frames")
            if self._previous_callback is not None and self._previous_frames is not None:
                callback_gap = callback_time - self._previous_callback
                if callback_gap <= 0:
                    self._reasons.append("callback timestamps are not strictly increasing")
                else:
                    self._max_callback_gap = max(self._max_callback_gap, callback_gap)
                    if (self.config.max_callback_gap_s is not None
                            and callback_gap > self.config.max_callback_gap_s):
                        self._reasons.append("audio callback scheduling gap exceeds configured maximum")
            self._previous_adc = adc
            self._previous_callback = callback_time
            self._previous_frames = frame_count

        if block.input_overflow:
            self._reasons.append("PortAudio reported input overflow")
        self._block_count += 1
        self._frames += frame_count

    def finalize(
        self,
        capture: CaptureDiagnostics,
        playback: PlaybackDiagnostics | None = None,
    ) -> StreamIntegrityReport:
        if self._finalized:
            raise RuntimeError("stream monitor can only be finalized once")
        self._finalized = True
        reasons = list(dict.fromkeys(self._reasons))
        if self._block_count == 0:
            reasons.append("capture contains no audio blocks")
        if (self.config.expected_frames is not None
                and self._frames != self.config.expected_frames):
            reasons.append("captured frame count differs from the requested duration")
        clipping_fraction = (
            self._clipped / self._finite_samples if self._finite_samples else 0.0
        )
        if self._finite_samples and self._peak <= np.finfo(np.float32).tiny:
            reasons.append("capture contains no measurable digital signal")
        if clipping_fraction > self.config.max_clipping_fraction:
            reasons.append("capture clipping fraction exceeds configured maximum")
        if capture.callback_input_overflows:
            reasons.append("PortAudio input overflow counter is non-zero")
        if capture.dropped_blocks:
            reasons.append("capture callback queue dropped audio blocks")
        if capture.callback_errors:
            reasons.append("capture callback reported an error")
        output_underflows = 0
        playback_completed: bool | None = None
        if playback is not None:
            output_underflows = playback.output_underflows
            playback_completed = playback.completed
            if (playback.first_output_dac_time_s is None
                    or not math.isfinite(playback.first_output_dac_time_s)):
                reasons.append("playback has no valid first-buffer DAC timestamp")
            if playback.output_underflows:
                reasons.append("PortAudio output underflow counter is non-zero")
            if not playback.completed or playback.frames_submitted != playback.total_frames:
                reasons.append("playback did not submit the complete excitation")
            if playback.callback_errors:
                reasons.append("playback callback reported an error")
        return StreamIntegrityReport(
            accepted=not reasons,
            reasons=tuple(dict.fromkeys(reasons)),
            block_count=self._block_count,
            total_frames=self._frames,
            duration_s=self._frames / self.config.sample_rate,
            channel_count=self._channels,
            peak=self._peak,
            clipping_fraction=clipping_fraction,
            nonfinite_sample_count=self._nonfinite,
            max_timestamp_error_samples=self._max_timestamp_error,
            max_callback_gap_s=self._max_callback_gap,
            input_overflows=capture.callback_input_overflows,
            dropped_blocks=capture.dropped_blocks,
            output_underflows=output_underflows,
            playback_completed=playback_completed,
        )
