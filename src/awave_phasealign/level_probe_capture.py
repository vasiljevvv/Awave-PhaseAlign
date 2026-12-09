"""Band-limited playback level probes and timestamp-aligned audio capture.

The probe is digital dBFS only. It never changes Windows volume, endpoint gain,
or microphone sensitivity and does not establish an acoustic SPL safety limit.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import queue
import sys
import threading
import time

import numpy as np

from .audio_backend import AudioBackend, AudioBlock, AudioDevice, AudioFormat
from .capture_pipeline import CaptureCancelledError, CapturePipelineError
from .level_calibration import LevelProbeReport
from .stream_monitor import CaptureStreamMonitor, StreamMonitorConfig


@dataclass(frozen=True)
class LevelProbeSignal:
    stereo: np.ndarray
    sample_rate: int
    active_start_sample: int
    active_end_sample: int
    low_hz: float
    high_hz: float
    target_peak_dbfs: float

    @property
    def active_duration_s(self) -> float:
        return (self.active_end_sample - self.active_start_sample) / self.sample_rate


def build_band_limited_level_probe(
    *,
    sample_rate: int = 48_000,
    low_hz: float,
    high_hz: float,
    duration_s: float = 1.0,
    target_peak_dbfs: float = -36.0,
    output_channel: str = "left",
    pre_roll_s: float = 0.25,
    post_roll_s: float = 0.25,
    fade_s: float = 0.02,
    seed: int = 20261207,
) -> LevelProbeSignal:
    """Create deterministic, band-limited pink noise with silent lead/tail."""
    numeric = (low_hz, high_hz, duration_s, target_peak_dbfs, pre_roll_s, post_roll_s, fade_s)
    if not all(math.isfinite(float(v)) for v in numeric):
        raise ValueError("probe parameters must be finite")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate != 48_000:
        raise ValueError("level probes require a 48000 Hz sample rate")
    if not (20.0 <= low_hz < high_hz <= sample_rate / 2):
        raise ValueError("probe band must satisfy 20 Hz <= low_hz < high_hz <= Nyquist")
    if duration_s < 0.5 or pre_roll_s < 0.1 or post_roll_s < 0.1:
        raise ValueError("probe active, pre-roll and post-roll durations are too short")
    if not (-60.0 <= target_peak_dbfs <= -6.0):
        raise ValueError("probe peak must be between -60 and -6 dBFS")
    if fade_s <= 0 or fade_s * 2 >= duration_s:
        raise ValueError("fade duration must be positive and shorter than half the active duration")
    if output_channel not in {"left", "right", "both"}:
        raise ValueError("output_channel must be left, right or both")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    active_frames = int(round(duration_s * sample_rate))
    nfft = 1 << (active_frames - 1).bit_length()
    rng = np.random.default_rng(seed)
    frequencies = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    spectrum = np.zeros(len(frequencies), dtype=np.complex128)
    band = (frequencies >= low_hz) & (frequencies <= high_hz)
    if np.count_nonzero(band) < 4:
        raise ValueError("probe band is too narrow for a stable noise signal")
    random_values = rng.normal(size=np.count_nonzero(band)) + 1j * rng.normal(size=np.count_nonzero(band))
    spectrum[band] = random_values / np.sqrt(frequencies[band])
    spectrum[0] = 0.0
    noise = np.fft.irfft(spectrum, nfft)[:active_frames].astype(np.float64)
    fade_frames = max(2, int(round(fade_s * sample_rate)))
    envelope = np.ones(active_frames, dtype=np.float64)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade_frames))
    envelope[:fade_frames] = ramp
    envelope[-fade_frames:] = ramp[::-1]
    noise *= envelope
    peak = float(np.max(np.abs(noise)))
    if not math.isfinite(peak) or peak <= np.finfo(np.float64).tiny:
        raise ValueError("generated probe has no measurable energy")
    noise *= (10.0 ** (target_peak_dbfs / 20.0)) / peak

    pre = int(round(pre_roll_s * sample_rate))
    post = int(round(post_roll_s * sample_rate))
    active_start = pre
    active_end = pre + active_frames
    mono = np.zeros(pre + active_frames + post, dtype=np.float32)
    mono[active_start:active_end] = noise.astype(np.float32)
    stereo = np.zeros((len(mono), 2), dtype=np.float32)
    if output_channel in {"left", "both"}:
        stereo[:, 0] = mono
    if output_channel in {"right", "both"}:
        stereo[:, 1] = mono
    stereo.setflags(write=False)
    return LevelProbeSignal(
        stereo, sample_rate, active_start, active_end,
        float(low_hz), float(high_hz), float(target_peak_dbfs),
    )


def _dbfs(value: float) -> float:
    return 20.0 * math.log10(max(float(value), np.finfo(np.float64).tiny))


def execute_level_probe_capture(
    backend: AudioBackend,
    *,
    input_device: AudioDevice,
    output_device: AudioDevice,
    input_format: AudioFormat,
    output_format: AudioFormat,
    probe: LevelProbeSignal,
    expected_level_dbfs: float,
    input_channel: int,
    read_timeout_s: float = 0.25,
    total_timeout_s: float | None = None,
    cancel_event: threading.Event | None = None,
) -> LevelProbeReport:
    """Play one calibrated band-limited probe and capture its level statistics.

    ADC and DAC timestamps must share a usable PortAudio timebase. Capture begins
    before playback; the active and silent noise windows are located from the
    first output DAC timestamp, not from callback arrival order.
    """
    if not isinstance(probe, LevelProbeSignal):
        raise TypeError("probe must be a LevelProbeSignal")
    if (isinstance(probe.sample_rate, bool)
            or not isinstance(probe.sample_rate, int)
            or probe.sample_rate != 48_000):
        raise ValueError("level probe signal must declare a 48000 Hz sample rate")
    if (isinstance(probe.active_start_sample, bool)
            or not isinstance(probe.active_start_sample, int)
            or isinstance(probe.active_end_sample, bool)
            or not isinstance(probe.active_end_sample, int)):
        raise ValueError("probe active sample bounds must be integers")
    if not math.isfinite(expected_level_dbfs) or expected_level_dbfs > 0:
        raise ValueError("expected_level_dbfs must be finite and <= 0 dBFS")
    if isinstance(cancel_event, threading.Event) is False and cancel_event is not None:
        raise TypeError("cancel_event must be a threading.Event")
    if not math.isfinite(read_timeout_s) or read_timeout_s <= 0:
        raise ValueError("read_timeout_s must be positive and finite")
    input_format.validate(max_channels=input_device.max_input_channels)
    output_format.validate(max_channels=output_device.max_output_channels, allow_integer=False)
    if input_format.sample_rate != 48_000 or output_format.sample_rate != 48_000:
        raise ValueError("level probe input and output formats must both be 48000 Hz")
    if output_format.channels != 2 or output_format.dtype != "float32":
        raise ValueError("level probe playback requires stereo float32 output")
    if isinstance(input_channel, bool) or not isinstance(input_channel, int) or not 0 <= input_channel < input_format.channels:
        raise ValueError("input_channel is outside the selected microphone format")
    signal = np.asarray(probe.stereo)
    if signal.dtype != np.float32 or signal.ndim != 2 or signal.shape[1] != 2 or len(signal) < 1:
        raise ValueError("probe must contain a non-empty stereo float32 signal")
    if not np.all(np.isfinite(signal)) or float(np.max(np.abs(signal))) >= 1.0:
        raise ValueError("probe contains invalid or clipped playback samples")
    if probe.active_start_sample < int(0.1 * probe.sample_rate) or probe.active_end_sample > len(signal) - int(0.1 * probe.sample_rate):
        raise ValueError("probe must contain at least 100 ms of silent pre-roll and post-roll")
    if not (0 <= probe.active_start_sample < probe.active_end_sample <= len(signal)):
        raise ValueError("probe active sample bounds are invalid")
    if probe.active_end_sample - probe.active_start_sample < int(0.5 * probe.sample_rate):
        raise ValueError("probe active segment must be at least 500 ms")
    expected_peak = 10.0 ** (expected_level_dbfs / 20.0)
    actual_peak = float(np.max(np.abs(signal[probe.active_start_sample:probe.active_end_sample])))
    if not math.isclose(actual_peak, expected_peak, rel_tol=2e-5, abs_tol=1e-8):
        raise ValueError("probe waveform peak does not match expected_level_dbfs")
    if total_timeout_s is None:
        total_timeout_s = len(signal) / probe.sample_rate + 5.0
    if not math.isfinite(total_timeout_s) or total_timeout_s <= 0:
        raise ValueError("total_timeout_s must be positive and finite")

    monitor = CaptureStreamMonitor(StreamMonitorConfig(
        sample_rate=input_format.sample_rate, expected_frames=None,
        max_timestamp_error_samples=2.0, clipping_threshold=0.9999,
        max_clipping_fraction=0.0,
    ))
    capture = playback = None
    capture_stopped = False
    blocks: list[np.ndarray] = []
    first_adc_time: float | None = None
    last_adc_end: float | None = None
    dac_time: float | None = None
    started = None
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise CaptureCancelledError("level probe cancelled before streams were opened")
        capture = backend.open_input(input_device, input_format)
        playback = backend.open_output(output_device, output_format, signal)
        if cancel_event is not None and cancel_event.is_set():
            raise CaptureCancelledError("level probe cancelled before capture started")
        capture.start()
        if cancel_event is not None and cancel_event.is_set():
            raise CaptureCancelledError("level probe cancelled before playback started")
        playback.start()
        started = time.monotonic()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CaptureCancelledError("level probe cancelled by user")
            if dac_time is None:
                diagnostics = playback.diagnostics
                dac_time = diagnostics.first_output_dac_time_s
                if dac_time is not None and not math.isfinite(dac_time):
                    raise CapturePipelineError("playback reported a non-finite DAC timestamp")
            if dac_time is not None and last_adc_end is not None:
                required_end = dac_time + (len(signal) / probe.sample_rate) + 0.05
                if last_adc_end >= required_end:
                    break
            remaining = total_timeout_s - (time.monotonic() - started)
            if remaining <= 0:
                raise CapturePipelineError("level probe capture timed out")
            try:
                block = capture.read(timeout=min(read_timeout_s, remaining, 0.05 if cancel_event is not None else read_timeout_s))
            except (queue.Empty, TimeoutError):
                continue
            if (not isinstance(block, AudioBlock)
                    or block.samples.ndim != 2
                    or block.samples.dtype != np.float32
                    or block.samples.shape[1] != input_format.channels
                    or block.samples.shape[0] < 1):
                raise CapturePipelineError("audio backend returned an invalid level-probe capture block")
            if not math.isfinite(block.adc_time_s) or not math.isfinite(block.callback_time_s):
                raise CapturePipelineError("capture block contains a non-finite ADC/callback timestamp")
            if first_adc_time is None:
                first_adc_time = float(block.adc_time_s)
            monitor.add_block(block)
            blocks.append(np.array(block.samples[:, input_channel], dtype=np.float64, copy=True))
            last_adc_end = float(block.adc_time_s) + len(block.samples) / input_format.sample_rate
        remaining = total_timeout_s - (time.monotonic() - started)
        if remaining <= 0:
            raise CapturePipelineError("level probe timed out while waiting for playback to drain")
        playback.wait(timeout=remaining)
        capture.stop()
        capture_stopped = True
        integrity = monitor.finalize(capture.diagnostics, playback.diagnostics)
        if not integrity.accepted:
            raise CapturePipelineError("level probe stream integrity rejected: " + "; ".join(integrity.reasons), integrity=integrity)
        if first_adc_time is None or dac_time is None or not math.isfinite(dac_time):
            raise CapturePipelineError("level probe lacks valid ADC/DAC timing information")
        if first_adc_time > dac_time + 0.02:
            raise CapturePipelineError("capture began after the output clock by more than 20 ms")
        recorded = np.concatenate(blocks)
        active_start_time = dac_time + probe.active_start_sample / probe.sample_rate
        noise_start_time = dac_time + max(0, probe.active_start_sample - int(0.15 * probe.sample_rate)) / probe.sample_rate
        noise_end_time = dac_time + (probe.active_start_sample - int(0.03 * probe.sample_rate)) / probe.sample_rate
        start_index = int(round((active_start_time - first_adc_time) * input_format.sample_rate))
        noise_start = int(round((noise_start_time - first_adc_time) * input_format.sample_rate))
        noise_end = int(round((noise_end_time - first_adc_time) * input_format.sample_rate))
        active_frames = probe.active_end_sample - probe.active_start_sample
        active_end = start_index + active_frames
        if noise_start < 0 or noise_end <= noise_start or active_end > len(recorded):
            raise CapturePipelineError("ADC/DAC timebase does not cover the probe noise and active windows")
        noise = recorded[noise_start:noise_end]
        active = recorded[start_index:active_end]
        if len(noise) < int(0.05 * input_format.sample_rate) or len(active) != active_frames:
            raise CapturePipelineError("captured level-probe analysis windows are incomplete")
        if not np.all(np.isfinite(noise)) or not np.all(np.isfinite(active)):
            raise CapturePipelineError("level probe contains non-finite microphone samples")
        noise_rms = float(np.sqrt(np.mean(noise * noise)))
        active_rms = float(np.sqrt(np.mean(active * active)))
        signal_rms = math.sqrt(max(active_rms * active_rms - noise_rms * noise_rms, np.finfo(np.float64).tiny))
        captured_peak = float(np.max(np.abs(active)))
        snr = 20.0 * math.log10(signal_rms / max(noise_rms, np.finfo(np.float64).tiny))

        # Assess level consistency across four independent portions of the
        # active signal. Remove the pre-roll noise power from each window.
        window_rms: list[float] = []
        window_centres: list[float] = []
        for window_index, window in enumerate(np.array_split(active, 4)):
            if len(window) < int(0.05 * input_format.sample_rate):
                raise CapturePipelineError("active probe is too short for level-stability analysis")
            window_power = float(np.mean(window * window))
            corrected = math.sqrt(max(
                window_power - noise_rms * noise_rms,
                np.finfo(np.float64).tiny,
            ))
            window_rms.append(corrected)
            window_centres.append((window_index + 0.5) / 4.0)
        window_values = np.asarray(window_rms, dtype=np.float64)
        mean_window = float(np.mean(window_values))
        variation = float(np.std(window_values) / max(mean_window, np.finfo(np.float64).tiny))
        window_db = 20.0 * np.log10(np.maximum(window_values, np.finfo(np.float64).tiny))
        drift_db = abs(float(np.polyfit(window_centres, window_db, 1)[0]))
        stable = variation <= 0.25 and drift_db <= 1.0

        report = LevelProbeReport(
            playback_level_dbfs=float(expected_level_dbfs),
            captured_peak_dbfs=_dbfs(captured_peak),
            signal_rms_dbfs=_dbfs(signal_rms),
            noise_rms_dbfs=_dbfs(noise_rms),
            snr_db=float(snr),
            clipping_fraction=integrity.clipping_fraction,
            stable=stable,
        )
        report.validate()
        return report
    finally:
        cleanup_errors: list[Exception] = []
        for stream, needs_stop in (
            (playback, playback is not None),
            (capture, capture is not None and not capture_stopped),
        ):
            if stream is None:
                continue
            if needs_stop:
                try:
                    stream.stop()
                except Exception as exc:
                    cleanup_errors.append(exc)
            try:
                stream.close()
            except Exception as exc:
                cleanup_errors.append(exc)
        if cleanup_errors and sys.exc_info()[0] is None:
            raise CapturePipelineError(
                "level probe stream cleanup failed: " + "; ".join(str(item) for item in cleanup_errors)
            ) from cleanup_errors[0]
