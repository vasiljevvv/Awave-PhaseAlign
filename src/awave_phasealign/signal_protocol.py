"""Acoustic marker/sweep/marker protocol and capture-clock correction.

This module is a DSP-agnostic measurement core. It does not control the DSP.
The caller must arrange the documented manual routing before playback.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ProtocolConfig:
    sample_rate: int = 48_000
    pre_roll_s: float = 0.250
    marker_duration_s: float = 0.025
    marker_gap_s: float = 0.250
    sweep_duration_s: float = 5.500
    sweep_start_hz: float = 20.0
    sweep_end_hz: float = 20_000.0
    marker_start_hz: float = 3_600.0
    marker_end_hz: float = 5_000.0
    marker_level: float = 0.18
    sweep_level: float = 0.12
    fade_duration_s: float = 0.020

    def validate(self) -> None:
        if not isinstance(self.sample_rate, (int, np.integer)) or self.sample_rate < 8_000:
            raise ValueError("sample_rate must be an integer of at least 8000 Hz")
        numeric = (self.pre_roll_s, self.marker_duration_s, self.marker_gap_s,
                   self.sweep_duration_s, self.sweep_start_hz, self.sweep_end_hz,
                   self.marker_start_hz, self.marker_end_hz, self.marker_level,
                   self.sweep_level, self.fade_duration_s)
        if not all(np.isfinite(value) for value in numeric):
            raise ValueError("all protocol parameters must be finite")
        if not (0.05 <= self.pre_roll_s <= 2.0):
            raise ValueError("pre_roll_s must be in [0.05, 2.0]")
        if not (0.015 <= self.marker_duration_s <= 0.5):
            raise ValueError("marker_duration_s must be in [0.015, 0.5]")
        if self.marker_gap_s < 0.05 or self.sweep_duration_s <= 0.1:
            raise ValueError("marker gap or sweep duration is too short")
        nyquist = self.sample_rate / 2
        if not (0 < self.marker_start_hz < self.marker_end_hz < nyquist):
            raise ValueError("marker band must be positive and below Nyquist")
        if not (0 < self.sweep_start_hz < self.sweep_end_hz < nyquist):
            raise ValueError("sweep band must be positive and below Nyquist")
        if not (0 < self.marker_level <= 0.5 and 0 < self.sweep_level <= 0.5):
            raise ValueError("signal levels must be in (0, 0.5]")
        if not (0 <= self.fade_duration_s < self.sweep_duration_s / 2):
            raise ValueError("invalid fade duration")


@dataclass(frozen=True)
class ProtocolSignal:
    stereo: np.ndarray
    sample_rate: int
    marker_1_sample: int
    sweep_start_sample: int
    marker_2_sample: int
    marker_length_samples: int

    @property
    def marker_separation_samples(self) -> int:
        return self.marker_2_sample - self.marker_1_sample


@dataclass(frozen=True)
class MarkerDetection:
    sample_position: float
    normalized_peak: float


@dataclass(frozen=True)
class ClockEstimate:
    capture_samples_per_playback_sample: float
    drift_ppm: float
    marker_1: MarkerDetection
    marker_2: MarkerDetection


@dataclass(frozen=True)
class QualityReport:
    accepted: bool
    reasons: tuple[str, ...]
    clipping_fraction: float
    marker_1_peak: float
    marker_2_peak: float
    drift_ppm: float


def _chirp(start_hz: float, end_hz: float, count: int, sample_rate: int) -> np.ndarray:
    t = np.arange(count, dtype=float) / sample_rate
    duration = count / sample_rate
    slope = (end_hz - start_hz) / duration
    phase = 2 * np.pi * (start_hz * t + 0.5 * slope * t * t)
    return np.sin(phase) * np.hanning(count)


def _log_sweep(start_hz: float, end_hz: float, count: int, sample_rate: int) -> np.ndarray:
    """Generate a logarithmic sine sweep for measurement excitation."""
    t = np.arange(count, dtype=float) / sample_rate
    duration = count / sample_rate
    log_ratio = np.log(end_hz / start_hz)
    phase = 2 * np.pi * start_hz * duration / log_ratio * (np.exp(t * log_ratio / duration) - 1.0)
    return np.sin(phase)


def _fade(signal: np.ndarray, fade_samples: int) -> np.ndarray:
    if fade_samples <= 0:
        return signal
    fade_samples = min(fade_samples, len(signal) // 2)
    result = signal.copy()
    ramp = np.sin(np.linspace(0, np.pi / 2, fade_samples, endpoint=True)) ** 2
    result[:fade_samples] *= ramp
    result[-fade_samples:] *= ramp[::-1]
    return result


def build_protocol(config: ProtocolConfig = ProtocolConfig(), *, sweep_channel: str = "left") -> ProtocolSignal:
    """Build stereo playback: reference markers on R, sweep on selected L/R.

    For measuring the right reference transducer itself, pass sweep_channel='right'.
    No DSP routing or settings are changed by this function.
    """
    config.validate()
    if sweep_channel not in {"left", "right"}:
        raise ValueError("sweep_channel must be 'left' or 'right'")
    sr = config.sample_rate
    marker_n = round(config.marker_duration_s * sr)
    gap_n = round(config.marker_gap_s * sr)
    sweep_n = round(config.sweep_duration_s * sr)
    fade_n = round(config.fade_duration_s * sr)
    marker = _chirp(config.marker_start_hz, config.marker_end_hz, marker_n, sr)
    marker *= config.marker_level / max(float(np.max(np.abs(marker))), 1e-12)
    sweep = _log_sweep(config.sweep_start_hz, config.sweep_end_hz, sweep_n, sr)
    sweep = _fade(sweep, fade_n)
    sweep *= config.sweep_level / max(float(np.max(np.abs(sweep))), 1e-12)

    marker_1 = round(config.pre_roll_s * sr)
    sweep_start = marker_1 + marker_n + gap_n
    marker_2 = sweep_start + sweep_n + gap_n
    total = marker_2 + marker_n
    stereo = np.zeros((total, 2), dtype=np.float64)
    stereo[marker_1:marker_1 + marker_n, 1] = marker
    stereo[marker_2:marker_2 + marker_n, 1] = marker
    sweep_idx = 0 if sweep_channel == "left" else 1
    stereo[sweep_start:sweep_start + sweep_n, sweep_idx] = sweep
    if not np.all(np.isfinite(stereo)) or np.max(np.abs(stereo)) >= 1.0:
        raise RuntimeError("generated playback signal is invalid or clips")
    return ProtocolSignal(stereo, sr, marker_1, sweep_start, marker_2, marker_n)


def _fft_valid_correlation(signal: np.ndarray, template: np.ndarray) -> np.ndarray:
    n = len(signal) + len(template) - 1
    nfft = 1 << (n - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(signal, nfft) * np.fft.rfft(template[::-1], nfft), nfft)
    return conv[len(template) - 1:len(signal)]


def _parabolic_offset(values: np.ndarray, peak_index: int) -> float:
    if peak_index <= 0 or peak_index >= len(values) - 1:
        return 0.0
    a, b, c = values[peak_index - 1:peak_index + 2]
    denom = a - 2 * b + c
    if abs(denom) < 1e-15:
        return 0.0
    return float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))


def detect_two_markers(
    recording: np.ndarray,
    marker_template: np.ndarray,
    *,
    expected_separation_samples: int,
    min_normalized_peak: float = 0.12,
    expected_first_marker_sample: int | None = None,
    first_marker_search_radius_samples: int = 24_000,
    separation_tolerance_fraction: float = 0.03,
) -> tuple[MarkerDetection, MarkerDetection]:
    """Detect two identical acoustic markers in a mono mic recording.

    expected_first_marker_sample is the playback pre-roll position in samples;
    the search radius absorbs unknown capture-start and acoustic latency.
    """
    x = np.asarray(recording, dtype=float)
    template = np.asarray(marker_template, dtype=float)
    if x.ndim != 1 or template.ndim != 1:
        raise ValueError("recording and marker template must be one-dimensional mono signals")
    if len(x) < 2 * len(template) or len(template) < 16:
        raise ValueError("recording/template is too short")
    if not (0 < min_normalized_peak <= 1):
        raise ValueError("min_normalized_peak must be in (0, 1]")
    if not (0 < separation_tolerance_fraction < 0.5):
        raise ValueError("separation_tolerance_fraction must be in (0, 0.5)")
    if not isinstance(expected_separation_samples, (int, np.integer)) or expected_separation_samples <= len(template):
        raise ValueError("expected_separation_samples must be an integer longer than the marker")
    if not isinstance(first_marker_search_radius_samples, (int, np.integer)) or first_marker_search_radius_samples < 0:
        raise ValueError("first_marker_search_radius_samples must be a non-negative integer")
    if expected_first_marker_sample is not None and (not isinstance(expected_first_marker_sample, (int, np.integer)) or expected_first_marker_sample < 0):
        raise ValueError("expected_first_marker_sample must be a non-negative integer")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(template)):
        raise ValueError("recording and marker template must be finite")
    template_energy = float(np.dot(template, template))
    if template_energy <= 1e-15:
        raise ValueError("marker template has negligible energy")

    corr = _fft_valid_correlation(x, template)
    energy = np.concatenate(([0.0], np.cumsum(x * x)))
    local_energy = energy[len(template):] - energy[:-len(template)]
    denom = np.sqrt(np.maximum(local_energy * template_energy, 1e-24))
    normalized = np.clip(np.abs(corr) / denom, 0.0, 1.0)

    if expected_first_marker_sample is None:
        search_lo, search_hi = 0, len(normalized)
    else:
        search_lo = max(0, expected_first_marker_sample - first_marker_search_radius_samples)
        search_hi = min(len(normalized), expected_first_marker_sample + first_marker_search_radius_samples + 1)
        if search_lo >= search_hi:
            raise ValueError("first marker search window lies outside recording")
    first_idx = search_lo + int(np.argmax(normalized[search_lo:search_hi]))
    first_peak = float(normalized[first_idx])
    if first_peak < min_normalized_peak:
        raise ValueError(f"first marker not detected reliably ({first_peak:.3f})")

    tolerance = max(3, int(expected_separation_samples * separation_tolerance_fraction))
    lo = max(0, first_idx + expected_separation_samples - tolerance)
    hi = min(len(normalized), first_idx + expected_separation_samples + tolerance + 1)
    if lo >= hi:
        raise ValueError("second marker search window lies outside recording")
    second_idx = lo + int(np.argmax(normalized[lo:hi]))
    second_peak = float(normalized[second_idx])
    if second_peak < min_normalized_peak:
        raise ValueError(f"second marker not detected reliably ({second_peak:.3f})")

    p1 = first_idx + _parabolic_offset(normalized, first_idx)
    p2 = second_idx + _parabolic_offset(normalized, second_idx)
    return MarkerDetection(float(p1), first_peak), MarkerDetection(float(p2), second_peak)


def estimate_clock_drift(
    markers: tuple[MarkerDetection, MarkerDetection], playback_marker_separation_samples: int
) -> ClockEstimate:
    if not isinstance(playback_marker_separation_samples, (int, np.integer)) or playback_marker_separation_samples <= 0:
        raise ValueError("playback marker separation must be a positive integer")
    m1, m2 = markers
    values = (m1.sample_position, m2.sample_position, m1.normalized_peak, m2.normalized_peak)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("marker detections must contain finite values")
    if not (0 <= m1.normalized_peak <= 1 and 0 <= m2.normalized_peak <= 1):
        raise ValueError("normalized marker peaks must be in [0, 1]")
    captured_delta = m2.sample_position - m1.sample_position
    if captured_delta <= 0:
        raise ValueError("markers are reversed or coincident")
    ratio = captured_delta / playback_marker_separation_samples
    return ClockEstimate(ratio, (ratio - 1.0) * 1_000_000.0, m1, m2)


def resample_to_playback_clock(recording: np.ndarray, clock_ratio: float) -> np.ndarray:
    """Prototype linear interpolation; not a production-quality audio resampler.

    Production FRF analysis must use a validated windowed-sinc or polyphase
    resampler. This function exists for early pipeline tests only.
    """
    x = np.asarray(recording, dtype=float)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("recording must be a one-dimensional signal with at least two samples")
    if not np.all(np.isfinite(x)) or not np.isfinite(clock_ratio) or clock_ratio <= 0:
        raise ValueError("recording and clock_ratio must be finite; ratio must be positive")
    out_n = max(1, int(np.floor((len(x) - 1) / clock_ratio)) + 1)
    source_positions = np.arange(out_n, dtype=float) * clock_ratio
    return np.interp(source_positions, np.arange(len(x), dtype=float), x)


def assess_capture_quality(
    recording: np.ndarray,
    clock: ClockEstimate,
    *,
    max_abs_drift_ppm: float = 2_000.0,
    min_marker_peak: float = 0.20,
    max_clipping_fraction: float = 1e-4,
) -> QualityReport:
    """Preliminary protocol gate; this does NOT validate sweep SNR or IR quality."""
    x = np.asarray(recording, dtype=float)
    if x.ndim != 1 or len(x) == 0 or not np.all(np.isfinite(x)):
        raise ValueError("recording must be a non-empty finite mono signal")
    if (not np.isfinite(max_abs_drift_ppm) or max_abs_drift_ppm <= 0
            or not np.isfinite(min_marker_peak) or not (0 <= min_marker_peak <= 1)
            or not np.isfinite(max_clipping_fraction) or not (0 <= max_clipping_fraction <= 1)):
        raise ValueError("invalid protocol quality thresholds")
    if not np.isfinite(clock.drift_ppm):
        raise ValueError("clock estimate must be finite")
    clipping = float(np.mean(np.abs(x) >= 0.999))
    reasons: list[str] = []
    if clipping > max_clipping_fraction:
        reasons.append("microphone recording is clipped")
    if min(clock.marker_1.normalized_peak, clock.marker_2.normalized_peak) < min_marker_peak:
        reasons.append("timing marker correlation is too weak")
    if abs(clock.drift_ppm) > max_abs_drift_ppm:
        reasons.append("playback/recording clock drift exceeds configured limit")
    return QualityReport(
        accepted=not reasons,
        reasons=tuple(reasons),
        clipping_fraction=clipping,
        marker_1_peak=clock.marker_1.normalized_peak,
        marker_2_peak=clock.marker_2.normalized_peak,
        drift_ppm=clock.drift_ppm,
    )
