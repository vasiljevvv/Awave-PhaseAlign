"""Acoustic marker/sweep/marker protocol and capture-clock correction.

This module is a DSP-agnostic measurement core. It does not control the DSP.
The caller must arrange the documented manual routing before playback.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .quality import FrequencyDependentSnrReport, IrTailReport, SweepSnrReport
import numpy as np
from .excitation import ProbeSpec, generate_probe, generate_timing_marker


@dataclass(frozen=True)
class ProtocolConfig:
    sample_rate: int = 48_000
    pre_roll_s: float = 0.250
    marker_duration_s: float = 0.025
    marker_gap_s: float = 0.250
    marker_post_gap_s: float = 0.750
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
                   self.marker_post_gap_s, self.sweep_duration_s, self.sweep_start_hz, self.sweep_end_hz,
                   self.marker_start_hz, self.marker_end_hz, self.marker_level,
                   self.sweep_level, self.fade_duration_s)
        if not all(np.isfinite(value) for value in numeric):
            raise ValueError("all protocol parameters must be finite")
        if not (0.05 <= self.pre_roll_s <= 2.0):
            raise ValueError("pre_roll_s must be in [0.05, 2.0]")
        if not (0.015 <= self.marker_duration_s <= 0.5):
            raise ValueError("marker_duration_s must be in [0.015, 0.5]")
        if (self.marker_gap_s < 0.05 or self.marker_post_gap_s < 0.05
                or self.sweep_duration_s <= 0.1):
            raise ValueError("marker gaps or sweep duration are too short")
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
    marker_post_gap_samples: int
    sweep_channel: str
    sweep_length_samples: int
    sweep_start_frequency_hz: float
    sweep_end_frequency_hz: float
    marker_start_frequency_hz: float = 3_600.0
    marker_end_frequency_hz: float = 5_000.0

    def __post_init__(self) -> None:
        samples = np.asarray(self.stereo)
        if samples.ndim != 2 or samples.shape[1] != 2 or samples.shape[0] == 0:
            raise ValueError("protocol stereo signal must be a non-empty [frames, 2] array")
        if samples.dtype != np.float64:
            samples = np.asarray(samples, dtype=np.float64)
        if not np.all(np.isfinite(samples)):
            raise ValueError("protocol stereo signal must contain only finite samples")
        if float(np.max(np.abs(samples))) >= 1.0:
            raise ValueError("protocol stereo signal must remain below digital clipping")
        # A frozen dataclass does not freeze an ndarray. Use immutable bytes as
        # the backing store so neither the caller nor a playback consumer can
        # alter the excitation after its timing metadata has been established.
        immutable = np.frombuffer(samples.tobytes(order="C"), dtype=np.float64)
        object.__setattr__(self, "stereo", immutable.reshape(samples.shape))
        self.validate()

    def validate(self) -> None:
        integer_fields = (
            self.sample_rate, self.marker_1_sample, self.sweep_start_sample,
            self.marker_2_sample, self.marker_length_samples,
            self.marker_post_gap_samples, self.sweep_length_samples,
        )
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
               for value in integer_fields):
            raise ValueError("protocol timing metadata must use integer sample counts")
        if self.sample_rate < 8_000 or self.marker_1_sample < 0:
            raise ValueError("protocol sample rate or first marker position is invalid")
        if self.sweep_channel not in {"left", "right", "both"}:
            raise ValueError("protocol sweep channel is invalid")
        if self.marker_length_samples < 16 or self.sweep_length_samples < 1:
            raise ValueError("protocol marker or sweep length is invalid")
        if self.marker_post_gap_samples < 0:
            raise ValueError("protocol post-sweep marker gap cannot be negative")
        marker_1_end = self.marker_1_sample + self.marker_length_samples
        sweep_end = self.sweep_start_sample + self.sweep_length_samples
        marker_2_end = self.marker_2_sample + self.marker_length_samples
        if not (self.marker_1_sample < marker_1_end <= self.sweep_start_sample
                and sweep_end <= self.marker_2_sample
                and marker_2_end == len(self.stereo)):
            raise ValueError("protocol marker/sweep sample positions are inconsistent")
        if self.marker_2_sample - sweep_end != self.marker_post_gap_samples:
            raise ValueError("protocol post-sweep gap metadata does not match signal layout")
        if self.sample_rate <= 0 or not all(np.isfinite(value) for value in (
            self.sweep_start_frequency_hz, self.sweep_end_frequency_hz,
            self.marker_start_frequency_hz, self.marker_end_frequency_hz,
        )):
            raise ValueError("protocol frequency metadata is invalid")
        nyquist = self.sample_rate / 2
        if not (0 < self.sweep_start_frequency_hz < self.sweep_end_frequency_hz < nyquist):
            raise ValueError("protocol sweep frequency band is invalid")
        if not (0 < self.marker_start_frequency_hz < self.marker_end_frequency_hz < nyquist):
            raise ValueError("protocol marker frequency band is invalid")
        first_marker = self.stereo[self.marker_1_sample:marker_1_end]
        second_marker = self.stereo[self.marker_2_sample:marker_2_end]
        if not np.array_equal(first_marker, second_marker):
            raise ValueError("protocol reference markers must be identical")
        if np.any(first_marker[:, 0]) or not np.any(first_marker[:, 1]):
            raise ValueError("protocol reference markers must be present only on the right channel")
        sweep = self.stereo[self.sweep_start_sample:sweep_end]
        if self.sweep_channel == "both":
            if not np.any(sweep[:, 0]) or not np.array_equal(sweep[:, 0], sweep[:, 1]):
                raise ValueError("a stereo group sweep requires identical synchronized excitation on left and right")
        elif self.sweep_channel == "left":
            if not np.any(sweep[:, 0]) or np.any(sweep[:, 1]):
                raise ValueError("left-only sweep channel layout is inconsistent")
        elif not np.any(sweep[:, 1]) or np.any(sweep[:, 0]):
            raise ValueError("right-only sweep channel layout is inconsistent")
        active = np.zeros(len(self.stereo), dtype=np.bool_)
        active[self.marker_1_sample:marker_1_end] = True
        active[self.sweep_start_sample:sweep_end] = True
        active[self.marker_2_sample:marker_2_end] = True
        if np.any(self.stereo[~active]):
            raise ValueError("protocol contains unexpected playback outside marker and sweep windows")

    @property
    def marker_separation_samples(self) -> int:
        return self.marker_2_sample - self.marker_1_sample


@dataclass(frozen=True)
class MarkerDetection:
    sample_position: float
    normalized_peak: float


@dataclass(frozen=True)
class ClockEstimate:
    """Residual capture/playback clock ratio after nominal sample-rate conversion."""
    capture_samples_per_playback_sample: float
    drift_ppm: float
    marker_1: MarkerDetection
    marker_2: MarkerDetection


def timing_uncertainty_phase_degrees(
    frequency_hz: float,
    timing_uncertainty_samples: float,
    sample_rate: float,
) -> float:
    """Convert an absolute timing-error bound into phase-error degrees.

    This is a deterministic sensitivity bound, not an estimate of actual
    measurement uncertainty. The caller must supply a timing bound established
    from repeat measurements or a validated capture-quality model.
    """
    values = (frequency_hz, timing_uncertainty_samples, sample_rate)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("frequency, timing uncertainty and sample rate must be finite")
    if frequency_hz <= 0 or timing_uncertainty_samples < 0 or sample_rate <= 0:
        raise ValueError("frequency and sample rate must be positive; timing uncertainty non-negative")
    if frequency_hz > sample_rate / 2:
        raise ValueError("frequency must not exceed Nyquist")
    return float(360.0 * frequency_hz * timing_uncertainty_samples / sample_rate)


@dataclass(frozen=True)
class QualityReport:
    accepted: bool
    reasons: tuple[str, ...]
    clipping_fraction: float
    marker_1_peak: float
    marker_2_peak: float
    drift_ppm: float


def estimate_sweep_start_sample(
    first_marker: MarkerDetection,
    protocol: ProtocolSignal,
    *,
    clock_ratio: float = 1.0,
) -> float:
    """Map the first raw-capture marker position into playback-clock samples.

    clock_ratio is capture samples / playback sample. Since the resampler
    output sample n reads the raw capture at n * clock_ratio, a detected raw
    marker position must first be divided by clock_ratio before adding the
    known playback-sample interval from marker to sweep.
    """
    if not np.isfinite(first_marker.sample_position) or first_marker.sample_position < 0:
        raise ValueError("first marker position must be finite and non-negative")
    if not np.isfinite(clock_ratio) or clock_ratio <= 0:
        raise ValueError("clock_ratio must be finite and positive")
    corrected_marker_position = first_marker.sample_position / clock_ratio
    return float(corrected_marker_position + protocol.sweep_start_sample - protocol.marker_1_sample)


def build_protocol(config: ProtocolConfig = ProtocolConfig(), *, sweep_channel: str = "left") -> ProtocolSignal:
    """Build stereo playback: reference markers on R, sweep on selected L/R.

    For measuring the right reference transducer itself, pass sweep_channel='right'.
    No DSP routing or settings are changed by this function.
    """
    config.validate()
    if sweep_channel not in {"left", "right", "both"}:
        raise ValueError("sweep_channel must be 'left', 'right' or 'both'")
    sr = config.sample_rate
    marker_n = round(config.marker_duration_s * sr)
    pre_gap_n = round(config.marker_gap_s * sr)
    post_gap_n = round(config.marker_post_gap_s * sr)
    sweep_n = round(config.sweep_duration_s * sr)
    marker = generate_timing_marker(
        sample_rate=sr,
        duration_s=config.marker_duration_s,
        low_hz=config.marker_start_hz,
        high_hz=config.marker_end_hz,
        peak_level_dbfs=20.0 * np.log10(config.marker_level),
    ).samples
    sweep = generate_probe(ProbeSpec(
        sample_rate=sr,
        duration_s=config.sweep_duration_s,
        low_hz=config.sweep_start_hz,
        high_hz=config.sweep_end_hz,
        peak_level_dbfs=20.0 * np.log10(config.sweep_level),
        sweep="log",
        fade_duration_s=config.fade_duration_s,
    )).samples

    marker_1 = round(config.pre_roll_s * sr)
    sweep_start = marker_1 + marker_n + pre_gap_n
    marker_2 = sweep_start + sweep_n + post_gap_n
    total = marker_2 + marker_n
    stereo = np.zeros((total, 2), dtype=np.float64)
    stereo[marker_1:marker_1 + marker_n, 1] = marker
    stereo[marker_2:marker_2 + marker_n, 1] = marker
    sweep_indices = (0, 1) if sweep_channel == "both" else ((0,) if sweep_channel == "left" else (1,))
    for sweep_idx in sweep_indices:
        stereo[sweep_start:sweep_start + sweep_n, sweep_idx] = sweep
    if not np.all(np.isfinite(stereo)) or np.max(np.abs(stereo)) >= 1.0:
        raise RuntimeError("generated playback signal is invalid or clips")
    return ProtocolSignal(
        stereo, sr, marker_1, sweep_start, marker_2, marker_n, post_gap_n,
        sweep_channel, sweep_n, config.sweep_start_hz, config.sweep_end_hz,
        config.marker_start_hz, config.marker_end_hz,
    )


def _fft_valid_correlation(signal: np.ndarray, template: np.ndarray) -> np.ndarray:
    n = len(signal) + len(template) - 1
    nfft = 1 << (n - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(signal, nfft) * np.fft.rfft(template[::-1], nfft), nfft)
    return conv[len(template) - 1:len(signal)]


def _unwrap_phase_by_valid_runs(
    transfer: np.ndarray, valid_mask: np.ndarray,
) -> np.ndarray:
    """Unwrap phase independently inside each contiguous valid frequency run.

    Phase branches across invalid gaps are intentionally not connected: the
    missing band provides no evidence for choosing a 2π branch offset.
    """
    values = np.asarray(transfer, dtype=np.complex128)
    valid = np.asarray(valid_mask)
    if values.ndim != 1 or valid.shape != values.shape or valid.dtype != np.bool_:
        raise ValueError("transfer and boolean valid_mask must be matching 1D arrays")
    if not np.all(np.isfinite(values[valid])):
        raise ValueError("valid transfer bins must contain finite complex values")
    phase = np.full(len(values), np.nan, dtype=np.float64)
    indices = np.flatnonzero(valid)
    if indices.size:
        runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        for run in runs:
            phase[run] = np.rad2deg(np.unwrap(np.angle(values[run])))
    return phase


def _parabolic_offset(values: np.ndarray, peak_index: int) -> float:
    if peak_index <= 0 or peak_index >= len(values) - 1:
        return 0.0
    a, b, c = values[peak_index - 1:peak_index + 2]
    denom = a - 2 * b + c
    if abs(denom) < 1e-15:
        return 0.0
    return float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))


def _refine_marker_pair_separation(
    recording: np.ndarray,
    first_position: float,
    second_position: float,
    marker_length: int,
) -> tuple[float, float]:
    """Refine the interval by cross-correlating the two received marker waveforms.

    Both markers traverse the same unchanged reference acoustic path. Their
    pairwise correlation cancels much of the template-mismatch bias that can
    affect two independently matched-filtered markers at different fractional
    sample phases. Returns (corrected_second_position, normalized_similarity).
    """
    pad = min(1024, max(256, marker_length // 3))
    segment_length = marker_length + 2 * pad

    def extract(position: float) -> np.ndarray:
        start = int(round(position)) - pad
        end = start + segment_length
        segment = np.zeros(segment_length, dtype=np.float64)
        source_start = max(0, start)
        source_end = min(len(recording), end)
        if source_end > source_start:
            segment[source_start - start:source_end - start] = recording[source_start:source_end]
        return segment

    first = extract(first_position)
    second = extract(second_position)
    first -= np.mean(first)
    second -= np.mean(second)
    taper = np.hanning(segment_length)
    first *= taper
    second *= taper
    energy_product = float(np.dot(first, first) * np.dot(second, second))
    if energy_product <= 1e-24:
        raise ValueError("timing marker pair has insufficient energy for relative refinement")

    correlation = np.correlate(first, second, mode="full")
    center = segment_length - 1
    # Pair correlation compensates waveform-template mismatch, but must not
    # absorb arbitrarily large path changes as clock drift. Retain a modest
    # window for realistic marker-shape and interpolation differences;
    # reaching its boundary is treated as an unstable reference path.
    max_lag = 16
    local = correlation[center - max_lag:center + max_lag + 1]
    local_index = int(np.argmax(local))
    if local_index in (0, len(local) - 1):
        raise ValueError(
            "timing marker path changed or marker-pair alignment is ambiguous"
        )
    lag = float(local_index - max_lag)
    if 0 < local_index < len(local) - 1:
        a, b, d = local[local_index - 1:local_index + 2]
        curvature = a - 2.0 * b + d
        if abs(curvature) > 1e-15:
            lag += float(np.clip(0.5 * (a - d) / curvature, -0.5, 0.5))
    similarity = float(np.clip(np.max(local) / np.sqrt(energy_product), 0.0, 1.0))
    if similarity < 0.20:
        raise ValueError(
            f"timing markers do not match the same stable acoustic path (similarity {similarity:.3f})"
        )
    # `lag` is the relative sub-sample offset between segments whose origins
    # are the rounded marker positions. Apply it to the rounded separation,
    # not to the already fractional template estimate (that would subtract the
    # fractional offset twice).
    rounded_separation = round(second_position) - round(first_position)
    corrected_second = first_position + rounded_separation - lag
    return float(corrected_second), similarity


def _normalized_template_score_at_position(
    recording: np.ndarray,
    template: np.ndarray,
    start_position: float,
) -> float:
    """Return normalized template fit at a fractional start position."""
    x = np.asarray(recording, dtype=np.float64)
    t = np.asarray(template, dtype=np.float64)
    start = float(start_position)
    if (not np.isfinite(start) or start < 0
            or start + len(t) > len(x) or len(t) == 0):
        return 0.0
    positions = start + np.arange(len(t), dtype=np.float64)
    window = _sample_fractional_positions(x, positions)
    denominator = float(np.sqrt(np.dot(window, window) * np.dot(t, t)))
    if denominator <= 1e-24:
        return 0.0
    return float(np.clip(abs(np.dot(window, t)) / denominator, 0.0, 1.0))


def _both_marker_fits_improved(
    original_fits: tuple[float, float],
    scaled_fits: tuple[float, float],
    *,
    min_improvement: float = 1e-4,
) -> bool:
    """Require the scaled template to improve each marker independently."""
    return all(
        np.isfinite(original) and np.isfinite(scaled)
        and scaled > original + min_improvement
        for original, scaled in zip(original_fits, scaled_fits)
    ) and len(original_fits) == 2 and len(scaled_fits) == 2


def _scale_marker_template_for_capture_clock(
    template: np.ndarray,
    capture_samples_per_playback_sample: float,
) -> np.ndarray:
    """Resample the marker template onto the estimated capture-clock grid."""
    values = np.asarray(template, dtype=np.float64)
    ratio = float(capture_samples_per_playback_sample)
    if values.ndim != 1 or len(values) < 16 or not np.all(np.isfinite(values)):
        raise ValueError("marker template must be a finite one-dimensional signal")
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("capture clock ratio must be positive and finite")
    if abs(ratio - 1.0) < 1e-14:
        return values.copy()

    output_count = max(16, int(np.floor((len(values) - 1) * ratio)) + 1)
    padding = 64
    padded = np.pad(values, (padding, padding))
    playback_positions = (
        np.arange(output_count, dtype=np.float64) / ratio + padding
    )
    scaled = _sample_fractional_positions(padded, playback_positions)
    if not np.all(np.isfinite(scaled)) or float(np.dot(scaled, scaled)) <= 1e-24:
        raise ArithmeticError("clock-scaled marker template is invalid")
    return scaled


def _refine_template_peak(
    recording: np.ndarray, template: np.ndarray, coarse_position: int
) -> float:
    """Refine marker start by direct fractional-delay template fitting.

    Candidate starts are restricted to positions where the complete marker
    lies inside the recording. This is important near the end of a capture:
    the coarse matched-filter search may include partial windows, but fitting
    a complete template against zero-padded/out-of-range samples would bias
    the score and can create a degenerate interpolation kernel.
    """
    x = np.asarray(recording, dtype=np.float64)
    t = np.asarray(template, dtype=np.float64)
    if x.ndim != 1 or t.ndim != 1 or len(t) < 16:
        raise ValueError("recording and marker template must be one-dimensional")
    if len(x) < len(t):
        raise ValueError("recording is shorter than the marker template")
    template_energy = float(np.dot(t, t))
    if not np.isfinite(template_energy) or template_energy <= 1e-24:
        raise ValueError("marker template has negligible energy")

    # The full template must remain within the captured signal. Keep the
    # fractional endpoints inclusive; interpolation itself handles the
    # finite support at the recording boundaries.
    min_start = 0.0
    max_start = float(len(x) - len(t))

    def fit_grid(shifts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        valid_shifts = shifts[(shifts >= min_start) & (shifts <= max_start)]
        if len(valid_shifts) == 0:
            raise ValueError("marker refinement window lies outside recording")
        sample_positions = (
            valid_shifts[:, None] + np.arange(len(t), dtype=np.float64)[None, :]
        )
        sampled = _sample_fractional_positions(x, sample_positions.ravel()).reshape(
            len(valid_shifts), len(t)
        )
        local_energy = np.sum(sampled * sampled, axis=1)
        denominator = np.sqrt(np.maximum(local_energy * template_energy, 1e-24))
        return np.abs(sampled @ t) / denominator, valid_shifts

    # The integer matched-filter peak is only a coarse locator. A tapered
    # marker can have a broad correlation lobe, so search ±8 samples first.
    coarse_step = 1.0 / 8.0
    coarse_shifts = coarse_position + np.arange(-64, 65, dtype=np.float64) * coarse_step
    coarse_scores, valid_coarse_shifts = fit_grid(coarse_shifts)
    coarse_best = valid_coarse_shifts[int(np.argmax(coarse_scores))]

    fine_step = 1.0 / 128.0
    fine_shifts = coarse_best + np.arange(-64, 65, dtype=np.float64) * fine_step
    fine_scores, valid_fine_shifts = fit_grid(fine_shifts)
    best = int(np.argmax(fine_scores))
    offset = _parabolic_offset(fine_scores, best) * fine_step
    return float(valid_fine_shifts[best] + offset)


def _refine_correlation_peak(values: np.ndarray, peak_index: int) -> float:
    """Refine a matched-filter peak on a 1/32-sample windowed-sinc grid."""
    grid_step = 1.0 / 32.0
    grid = peak_index + np.arange(-16, 17, dtype=np.float64) * grid_step
    sampled = _sample_fractional_positions(
        np.asarray(values, dtype=np.float64), grid
    )
    best = int(np.argmax(sampled))
    offset = _parabolic_offset(sampled, best) * grid_step
    return float(grid[best] + offset)


def detect_two_markers(
    recording: np.ndarray,
    marker_template: np.ndarray,
    *,
    expected_separation_samples: int,
    min_normalized_peak: float = 0.12,
    expected_first_marker_sample: int | None = None,
    first_marker_search_radius_samples: int = 24_000,
    max_separation_error_ppm: float = 2_000.0,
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
    if (not np.isfinite(max_separation_error_ppm)
            or not (0 < max_separation_error_ppm <= 100_000)):
        raise ValueError("max_separation_error_ppm must be in (0, 100000]")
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
    local_energy = np.maximum(energy[len(template):] - energy[:-len(template)], 0.0)
    # Do not let FFT round-off in silent windows become a unit-normalized
    # correlation peak. A local window must contain a meaningful fraction of
    # the strongest window energy before its normalized score is considered.
    maximum_window_energy = float(np.max(local_energy))
    energy_floor = max(maximum_window_energy * 1e-8, 1e-20)
    active_windows = local_energy > energy_floor
    normalized = np.zeros_like(corr, dtype=np.float64)
    normalized[active_windows] = np.clip(
        np.abs(corr[active_windows])
        / np.sqrt(local_energy[active_windows] * template_energy),
        0.0,
        1.0,
    )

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

    # Marker separation is governed by the relative sample-clock error,
    # not by a broad percentage of the multi-second protocol duration.
    # A wide search can accept an unrelated marker-like transient when the
    # actual second marker is missing. Keep only a small ppm-derived window.
    tolerance = max(
        3,
        int(np.ceil(expected_separation_samples * max_separation_error_ppm * 1e-6)),
    )
    lo = max(0, first_idx + expected_separation_samples - tolerance)
    hi = min(len(normalized), first_idx + expected_separation_samples + tolerance + 1)
    if lo >= hi:
        raise ValueError("second marker search window lies outside recording")
    second_idx = lo + int(np.argmax(normalized[lo:hi]))
    second_peak = float(normalized[second_idx])
    if second_peak < min_normalized_peak:
        raise ValueError(f"second marker not detected reliably ({second_peak:.3f})")

    # The capture clock stretches/compresses the marker waveform as well as
    # its separation. Estimate the coarse clock scale from the integer peaks,
    # then fit both absolute arrivals with a template on that capture grid.
    coarse_clock_ratio = (second_idx - first_idx) / expected_separation_samples
    p1_original = _refine_template_peak(x, template, first_idx)
    p2_original = _refine_template_peak(x, template, second_idx)
    capture_template = template
    p1, p2 = p1_original, p2_original

    if abs(coarse_clock_ratio - 1.0) > 1e-5:
        scaled_template = _scale_marker_template_for_capture_clock(
            template, coarse_clock_ratio,
        )
        scaled_p1 = _refine_template_peak(x, scaled_template, first_idx)
        scaled_p2 = _refine_template_peak(x, scaled_template, second_idx)
        # Compare fits after each template has received its own fractional
        # position refinement. A score at an integer coarse peak can unfairly
        # penalize the correctly scaled template by half a sample.
        original_fits = (
            _normalized_template_score_at_position(x, template, p1_original),
            _normalized_template_score_at_position(x, template, p2_original),
        )
        scaled_fits = (
            _normalized_template_score_at_position(x, scaled_template, scaled_p1),
            _normalized_template_score_at_position(x, scaled_template, scaled_p2),
        )
        # A separation change alone is ambiguous: it may be clock scale or an
        # acoustic-path delay change. Require a clear fit improvement at each
        # marker independently before using the capture-clock-scaled template.
        if _both_marker_fits_improved(original_fits, scaled_fits):
            capture_template = scaled_template
            p1, p2 = scaled_p1, scaled_p2
    p2, _pair_similarity = _refine_marker_pair_separation(
        x, p1, p2, len(capture_template),
    )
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




@dataclass(frozen=True)
class SweepDeconvolution:
    """Extracted measured IR and the matched reference kernel window."""
    impulse_response: np.ndarray
    reference_impulse_response: np.ndarray
    ir_start_sample: float
    expected_linear_peak_sample: float
    detected_peak_sample: float
    peak_value: float
    inverse_filter: np.ndarray
    sweep_start_hz: float
    sweep_end_hz: float
    sample_rate: int


def resample_to_playback_clock(
    recording: np.ndarray,
    clock_ratio: float,
    *,
    half_length: int = 32,
    beta: float = 8.6,
    cutoff_guard: float = 0.94,
) -> np.ndarray:
    """Band-limited windowed-sinc resampling from capture to playback clock.

    clock_ratio is capture-samples / playback-sample. The output sample n
    evaluates the captured waveform at source position n * clock_ratio.
    A Kaiser-windowed sinc kernel is evaluated directly, without SciPy.
    This is intended for offline measurement files, not real-time streaming.
    """
    x = np.asarray(recording, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("recording must be a one-dimensional signal with at least two samples")
    if not np.all(np.isfinite(x)) or not np.isfinite(clock_ratio) or clock_ratio <= 0:
        raise ValueError("recording and clock_ratio must be finite; ratio must be positive")
    if not isinstance(half_length, (int, np.integer)) or not (8 <= half_length <= 256):
        raise ValueError("half_length must be an integer in [8, 256]")
    if not np.isfinite(beta) or not (0 <= beta <= 20):
        raise ValueError("beta must be in [0, 20]")
    if not np.isfinite(cutoff_guard) or not (0.5 <= cutoff_guard <= 1.0):
        raise ValueError("cutoff_guard must be in [0.5, 1]")
    if abs(clock_ratio - 1.0) < 1e-14:
        return x.copy()

    output_count = max(1, int(np.floor((len(x) - 1) / clock_ratio)) + 1)
    output_positions = np.arange(output_count, dtype=np.float64) * clock_ratio
    cutoff = 0.5 * min(1.0, 1.0 / clock_ratio) * cutoff_guard
    offsets = np.arange(-half_length + 1, half_length + 1, dtype=np.int64)
    window_denominator = np.i0(beta)
    result = np.empty(output_count, dtype=np.float64)

    # Chunking bounds temporary arrays for long 256k sweeps and recordings.
    chunk_size = max(1, min(8192, 2_000_000 // len(offsets)))
    for begin in range(0, output_count, chunk_size):
        end = min(output_count, begin + chunk_size)
        positions = output_positions[begin:end]
        centers = np.floor(positions).astype(np.int64)
        indices = centers[:, None] + offsets[None, :]
        distance = positions[:, None] - indices
        normalized_distance = distance / half_length
        inside = np.abs(normalized_distance) < 1.0
        window = np.zeros_like(distance)
        window[inside] = (
            np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - normalized_distance[inside] ** 2)))
            / window_denominator
        )
        kernel = (2.0 * cutoff) * np.sinc(2.0 * cutoff * distance) * window
        valid = (indices >= 0) & (indices < len(x))
        kernel *= valid
        weight_sum = np.sum(kernel, axis=1)
        if np.any(np.abs(weight_sum) < 1e-12):
            raise ArithmeticError("resampler encountered a degenerate interpolation kernel")
        kernel /= weight_sum[:, None]
        safe_indices = np.clip(indices, 0, len(x) - 1)
        result[begin:end] = np.sum(x[safe_indices] * kernel, axis=1)
    return result


def resample_nominal_sample_rate(
    recording: np.ndarray,
    capture_sample_rate: int,
    playback_sample_rate: int,
) -> np.ndarray:
    """Convert native capture rate to protocol rate before clock-drift analysis.

    Uses a longer window for large downsampling ratios and a full-Nyquist
    Kaiser-windowed sinc cutoff. The caller must keep the requested sweep and
    marker bands inside the usable capture passband.
    """
    for name, value in (
        ("capture_sample_rate", capture_sample_rate),
        ("playback_sample_rate", playback_sample_rate),
    ):
        if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                or value < 8_000):
            raise ValueError(f"{name} must be an integer >= 8000 Hz")
    ratio = float(capture_sample_rate) / float(playback_sample_rate)
    scale = max(ratio, 1.0 / ratio)
    if scale > 16.0:
        raise ValueError("nominal sample-rate ratio exceeds the supported conversion range")
    half_length = min(256, max(32, int(np.ceil(16.0 * scale))))
    return resample_to_playback_clock(
        recording,
        ratio,
        half_length=half_length,
        cutoff_guard=1.0,
    )


def build_inverse_sweep(
    excitation: np.ndarray,
    *,
    sample_rate: int,
    start_hz: float,
    end_hz: float,
    normalization: str = "unit_peak",
) -> np.ndarray:
    """Build the Farina-style inverse filter for a logarithmic sine sweep.

    The input must be the exact, unwindowed/log-sweep excitation used for
    playback (including its amplitude envelope). The inverse is time-reversed
    and exponentially weighted. Unit-peak normalization makes the ideal
    linear-system impulse peak approximately one.
    """
    x = np.asarray(excitation, dtype=np.float64)
    if x.ndim != 1 or len(x) < 32 or not np.all(np.isfinite(x)):
        raise ValueError("excitation must be a finite one-dimensional sweep of at least 32 samples")
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if not (np.isfinite(start_hz) and np.isfinite(end_hz)
            and 0 < start_hz < end_hz < sample_rate / 2):
        raise ValueError("sweep frequencies must be positive, ordered and below Nyquist")
    if normalization not in {"unit_peak", "none"}:
        raise ValueError("normalization must be 'unit_peak' or 'none'")
    log_ratio = np.log(end_hz / start_hz)
    envelope = np.exp(-np.arange(len(x), dtype=np.float64) * log_ratio / len(x))
    inverse = x[::-1] * envelope
    if normalization == "unit_peak":
        correlation = _fft_full_convolution(x, inverse)
        # Normalize at the linear autocorrelation peak, not an earlier harmonic.
        peak = float(abs(correlation[len(x) - 1]))
        if not np.isfinite(peak) or peak <= 1e-15:
            raise ArithmeticError("inverse sweep normalization failed")
        inverse /= peak
    return inverse


def _fft_full_convolution(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    output_length = len(a) + len(b) - 1
    fft_length = 1 << (output_length - 1).bit_length()
    product = np.fft.rfft(a, fft_length) * np.fft.rfft(b, fft_length)
    return np.fft.irfft(product, fft_length)[:output_length]


def _sample_fractional_positions(
    signal: np.ndarray, positions: np.ndarray, *, half_length: int = 32, beta: float = 8.6
) -> np.ndarray:
    """Windowed-sinc interpolation at arbitrary sample positions, chunked."""
    x = np.asarray(signal, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    if x.ndim != 1 or pos.ndim != 1 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(pos)):
        raise ValueError("signal and sample positions must be finite one-dimensional arrays")
    if len(x) < 2 or half_length < 8:
        raise ValueError("signal or interpolation support is too short")
    offsets = np.arange(-half_length + 1, half_length + 1, dtype=np.int64)
    denominator = np.i0(beta)
    result = np.empty(len(pos), dtype=np.float64)
    chunk_size = max(1, min(8192, 2_000_000 // len(offsets)))
    for begin in range(0, len(pos), chunk_size):
        end = min(len(pos), begin + chunk_size)
        current = pos[begin:end]
        centers = np.floor(current).astype(np.int64)
        indices = centers[:, None] + offsets[None, :]
        distance = current[:, None] - indices
        normalized = distance / half_length
        inside = np.abs(normalized) < 1.0
        window = np.zeros_like(distance)
        window[inside] = np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - normalized[inside] ** 2))) / denominator
        kernel = np.sinc(distance) * window
        valid = (indices >= 0) & (indices < len(x))
        kernel *= valid
        sums = np.sum(kernel, axis=1)
        if np.any(np.abs(sums) < 1e-12):
            raise ArithmeticError("fractional interpolation encountered a degenerate kernel")
        kernel /= sums[:, None]
        safe_indices = np.clip(indices, 0, len(x) - 1)
        result[begin:end] = np.sum(x[safe_indices] * kernel, axis=1)
    return result


def deconvolve_log_sweep(
    recording: np.ndarray,
    excitation: np.ndarray,
    *,
    sample_rate: int,
    start_hz: float,
    end_hz: float,
    sweep_start_sample: float,
    ir_pre_s: float = 0.075,
    ir_post_s: float = 0.500,
    peak_search_pre_s: float = 0.010,
    peak_search_post_s: float = 0.100,
) -> SweepDeconvolution:
    """Deconvolve a recorded logarithmic sweep and extract its linear IR.

    The returned IR is positioned relative to the original recording through
    ir_start_sample. The expected linear-response peak is the excitation
    autocorrelation peak at sweep_start_sample + len(excitation) - 1.
    The local peak search permits positive acoustic/electronic latency but
    intentionally does not infer a DSP delay from a global IR maximum.
    """
    y = np.asarray(recording, dtype=np.float64)
    x = np.asarray(excitation, dtype=np.float64)
    if y.ndim != 1 or x.ndim != 1 or len(y) == 0 or len(x) < 32:
        raise ValueError("recording and excitation must be non-empty one-dimensional signals")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(x)):
        raise ValueError("recording and excitation must be finite")
    if not np.isfinite(sweep_start_sample) or sweep_start_sample < 0:
        raise ValueError("sweep_start_sample must be finite and non-negative")
    durations = (ir_pre_s, ir_post_s, peak_search_pre_s, peak_search_post_s)
    if not all(np.isfinite(v) and v >= 0 for v in durations) or ir_post_s <= 0:
        raise ValueError("IR and peak-search durations must be finite and non-negative")
    if sweep_start_sample + len(x) > len(y):
        raise ValueError("recording does not contain the complete excitation")
    inverse = build_inverse_sweep(
        x, sample_rate=sample_rate, start_hz=start_hz, end_hz=end_hz
    )
    deconvolved = _fft_full_convolution(y, inverse)
    expected_peak = float(sweep_start_sample + len(x) - 1)
    search_lo = max(0, int(np.floor(expected_peak - round(peak_search_pre_s * sample_rate))))
    search_hi = min(
        len(deconvolved),
        int(np.ceil(expected_peak + round(peak_search_post_s * sample_rate))) + 1,
    )
    if search_hi <= search_lo:
        raise ValueError("linear impulse peak search window is outside the deconvolution")
    local = np.abs(deconvolved[search_lo:search_hi])
    integer_peak = search_lo + int(np.argmax(local))
    oversample_step = 1.0 / 32.0
    peak_grid = integer_peak + np.arange(-16, 17, dtype=np.float64) * oversample_step
    peak_values = np.abs(_sample_fractional_positions(deconvolved, peak_grid))
    peak_index = int(np.argmax(peak_values))
    detected_peak = float(peak_grid[peak_index])
    if 0 < peak_index < len(peak_values) - 1:
        a, b, d = peak_values[peak_index - 1:peak_index + 2]
        curvature = a - 2.0 * b + d
        if abs(curvature) > 1e-15:
            detected_peak += float(np.clip(0.5 * (a - d) / curvature, -0.5, 0.5)) * oversample_step
    peak_value = float(_sample_fractional_positions(deconvolved, np.array([detected_peak]))[0])
    pre = round(ir_pre_s * sample_rate)
    post = round(ir_post_s * sample_rate)
    relative_positions = np.arange(-pre, post, dtype=np.float64)
    ir_start = float(detected_peak - pre)
    impulse = _sample_fractional_positions(deconvolved, detected_peak + relative_positions)
    reference_kernel = _fft_full_convolution(x, inverse)
    reference_center = len(x) - 1
    reference_impulse = _sample_fractional_positions(reference_kernel, reference_center + relative_positions)
    if len(reference_impulse) != len(impulse):
        raise RuntimeError("measured and reference IR windows have different lengths")
    return SweepDeconvolution(
        impulse_response=impulse,
        reference_impulse_response=reference_impulse,
        ir_start_sample=ir_start,
        expected_linear_peak_sample=expected_peak,
        detected_peak_sample=detected_peak,
        peak_value=peak_value,
        inverse_filter=inverse,
        sweep_start_hz=start_hz,
        sweep_end_hz=end_hz,
        sample_rate=sample_rate,
    )


@dataclass(frozen=True)
class ComplexFrequencyResponse:
    """Single-measurement complex FRF with an explicit phase reference.

    The direct full-sweep estimator uses the first acoustic timing marker as
    phase origin (time_origin_samples=0). The deconvolution-based helper stores
    the peak-to-reference correction in time_origin_samples.
    """
    frequencies_hz: np.ndarray
    transfer: np.ndarray
    magnitude_db: np.ndarray
    phase_deg: np.ndarray
    time_origin_samples: float
    valid_bins: np.ndarray


def compute_complex_frf(
    deconvolution: SweepDeconvolution,
    *,
    sample_rate: int,
    fft_length: int | None = None,
    window_alpha: float = 0.10,
    band_guard_fraction: float = 0.02,
) -> ComplexFrequencyResponse:
    """Calculate a calibrated one-sided complex FRF from measured/reference IR.

    Dividing the measured deconvolution window by the matched direct-path
    reference-kernel window removes the finite sweep/inverse-filter response.
    The residual time shift between detected and expected linear peaks is then
    restored as exp(-j*w*delay), preserving phase relative to sweep start.
    Bins outside the guarded excitation band are marked invalid (NaN).
    """
    ir = np.asarray(deconvolution.impulse_response, dtype=np.float64)
    reference_ir = np.asarray(deconvolution.reference_impulse_response, dtype=np.float64)
    if (ir.ndim != 1 or reference_ir.ndim != 1 or len(ir) < 2
            or len(reference_ir) != len(ir) or not np.all(np.isfinite(ir))
            or not np.all(np.isfinite(reference_ir))):
        raise ValueError("measured and reference IR windows must be finite and have equal length")
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if sample_rate != deconvolution.sample_rate:
        raise ValueError("FRF sample_rate must match the deconvolution sample_rate")
    if not np.isfinite(window_alpha) or not (0 <= window_alpha <= 1):
        raise ValueError("window_alpha must be in [0, 1]")
    if not np.isfinite(band_guard_fraction) or not (0 <= band_guard_fraction < 0.25):
        raise ValueError("band_guard_fraction must be in [0, 0.25)")
    if fft_length is None:
        fft_length = 1 << (len(ir) - 1).bit_length()
    if not isinstance(fft_length, (int, np.integer)) or fft_length < len(ir):
        raise ValueError("fft_length must be an integer no shorter than the IR")

    n = len(ir)
    if window_alpha == 0:
        window = np.ones(n, dtype=np.float64)
    else:
        position = np.linspace(0.0, 1.0, n)
        window = np.ones(n, dtype=np.float64)
        left = position < window_alpha / 2.0
        right = position > (1.0 - window_alpha / 2.0)
        window[left] = 0.5 * (1.0 + np.cos(np.pi * (2.0 * position[left] / window_alpha - 1.0)))
        window[right] = 0.5 * (1.0 + np.cos(np.pi * (2.0 * position[right] / window_alpha - 2.0 / window_alpha + 1.0)))

    frequencies = np.fft.rfftfreq(fft_length, d=1.0 / sample_rate)
    measured_spectrum = np.fft.rfft(ir * window, n=fft_length)
    reference_spectrum = np.fft.rfft(reference_ir * window, n=fft_length)
    reference_magnitude = np.abs(reference_spectrum)
    reference_floor = max(float(np.max(reference_magnitude)) * 1e-8, 1e-14)
    valid = (
        (frequencies >= deconvolution.sweep_start_hz * (1.0 + band_guard_fraction))
        & (frequencies <= deconvolution.sweep_end_hz * (1.0 - band_guard_fraction))
        & (reference_magnitude >= reference_floor)
    )
    if not np.any(valid):
        raise ValueError("no valid FRF bins remain inside the guarded sweep band")
    delay_samples = float(deconvolution.detected_peak_sample - deconvolution.expected_linear_peak_sample)
    transfer = np.full(len(frequencies), np.nan + 1j * np.nan, dtype=np.complex128)
    transfer[valid] = (
        measured_spectrum[valid] / reference_spectrum[valid]
        * np.exp(-2j * np.pi * frequencies[valid] * delay_samples / sample_rate)
    )
    magnitude_db = np.full(len(frequencies), np.nan, dtype=np.float64)
    phase_deg = np.full(len(frequencies), np.nan, dtype=np.float64)
    magnitude_db[valid] = 20.0 * np.log10(np.maximum(np.abs(transfer[valid]), 1e-15))
    phase_deg[:] = _unwrap_phase_by_valid_runs(transfer, valid)
    return ComplexFrequencyResponse(
        frequencies_hz=frequencies,
        transfer=transfer,
        magnitude_db=magnitude_db,
        phase_deg=phase_deg,
        time_origin_samples=delay_samples,
        valid_bins=valid,
    )



def compute_complex_frf_from_sweep(
    recording: np.ndarray,
    excitation: np.ndarray,
    sweep_start_sample: float,
    *,
    sample_rate: int,
    pre_s: float = 0.075,
    post_s: float = 0.500,
    sweep_start_hz: float,
    sweep_end_hz: float,
    fft_length: int | None = None,
    band_guard_fraction: float = 0.02,
    input_spectrum_floor_db: float = -80.0,
) -> ComplexFrequencyResponse:
    """Estimate complex FRF from the complete captured sweep response.

    The known playback sweep is placed on the same fractional sample origin as
    the capture segment. The output segment must include the complete acoustic
    response before and after the sweep. The ratio Y(f)/X(f) then preserves
    phase relative to the first acoustic timing marker without centering on an
    impulse peak or dividing two truncated inverse-sweep kernels.

    The pre/post windows must exclude the reference markers. The protocol's
    post-marker gap is therefore deliberately longer than the response window.
    """
    y = np.asarray(recording, dtype=np.float64)
    x = np.asarray(excitation, dtype=np.float64)
    if y.ndim != 1 or x.ndim != 1 or len(y) < 2 or len(x) < 32:
        raise ValueError("recording and excitation must be one-dimensional signals")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(x)):
        raise ValueError("recording and excitation must be finite")
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if not np.isfinite(sweep_start_sample):
        raise ValueError("sweep_start_sample must be finite")
    if (not np.isfinite(pre_s) or pre_s < 0
            or not np.isfinite(post_s) or post_s <= 0):
        raise ValueError("pre_s must be non-negative and post_s must be positive")
    if (not np.isfinite(band_guard_fraction)
            or not 0 <= band_guard_fraction < 0.25):
        raise ValueError("band_guard_fraction must be in [0, 0.25)")
    if (not np.isfinite(sweep_start_hz) or not np.isfinite(sweep_end_hz)
            or not 0 < sweep_start_hz < sweep_end_hz < sample_rate / 2):
        raise ValueError("sweep frequency limits must be ordered and below Nyquist")
    if not np.isfinite(input_spectrum_floor_db) or input_spectrum_floor_db >= 0:
        raise ValueError("input_spectrum_floor_db must be finite and negative")
    if not np.any(x):
        raise ValueError("excitation must contain non-zero samples")

    pre = int(round(pre_s * sample_rate))
    post = int(round(post_s * sample_rate))
    segment_start = int(np.floor(sweep_start_sample)) - pre
    segment_length = pre + len(x) + post
    segment_end = segment_start + segment_length
    if segment_start < 0 or segment_end > len(y):
        raise ValueError("recording does not contain the complete pre/sweep/post analysis window")
    measured = y[segment_start:segment_end]

    # Reconstruct the exact fractional placement of the playback sweep. Zero
    # padding is explicit so interpolation near sweep boundaries is unbiased.
    half_length = 32
    padded_excitation = np.pad(x, (half_length, half_length))
    relative_positions = (
        np.arange(segment_length, dtype=np.float64)
        - (sweep_start_sample - segment_start)
    )
    inside_support = (
        (relative_positions > -half_length)
        & (relative_positions < len(x) + half_length)
    )
    reference = np.zeros(segment_length, dtype=np.float64)
    reference[inside_support] = _sample_fractional_positions(
        padded_excitation,
        relative_positions[inside_support] + half_length,
        half_length=half_length,
    )

    if fft_length is None:
        fft_length = 1 << (segment_length - 1).bit_length()
    if not isinstance(fft_length, (int, np.integer)) or fft_length < segment_length:
        raise ValueError("fft_length must be an integer no shorter than the analysis window")

    frequencies = np.fft.rfftfreq(fft_length, d=1.0 / sample_rate)
    input_spectrum = np.fft.rfft(reference, n=fft_length)
    output_spectrum = np.fft.rfft(measured, n=fft_length)
    input_magnitude = np.abs(input_spectrum)
    maximum_input = float(np.max(input_magnitude))
    if maximum_input <= 1e-15:
        raise ValueError("playback sweep has negligible spectral energy")
    input_floor = max(
        maximum_input * 10.0 ** (input_spectrum_floor_db / 20.0), 1e-14
    )
    valid = (
        (frequencies >= sweep_start_hz * (1.0 + band_guard_fraction))
        & (frequencies <= sweep_end_hz * (1.0 - band_guard_fraction))
        & (input_magnitude >= input_floor)
    )
    if not np.any(valid):
        raise ValueError("no frequency bins have sufficient playback excitation")
    transfer = np.full(len(frequencies), np.nan + 1j * np.nan, dtype=np.complex128)
    transfer[valid] = output_spectrum[valid] / input_spectrum[valid]
    magnitude_db = np.full(len(frequencies), np.nan, dtype=np.float64)
    phase_deg = np.full(len(frequencies), np.nan, dtype=np.float64)
    magnitude_db[valid] = 20.0 * np.log10(np.maximum(np.abs(transfer[valid]), 1e-15))
    phase_deg[:] = _unwrap_phase_by_valid_runs(transfer, valid)
    return ComplexFrequencyResponse(
        frequencies_hz=frequencies,
        transfer=transfer,
        magnitude_db=magnitude_db,
        phase_deg=phase_deg,
        time_origin_samples=0.0,
        valid_bins=valid,
    )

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
        reasons.append("apparent playback/recording clock-ratio deviation exceeds configured limit; acoustic reference-path change cannot be excluded")
    return QualityReport(
        accepted=not reasons,
        reasons=tuple(reasons),
        clipping_fraction=clipping,
        marker_1_peak=clock.marker_1.normalized_peak,
        marker_2_peak=clock.marker_2.normalized_peak,
        drift_ppm=clock.drift_ppm,
    )


@dataclass(frozen=True)
class CaptureAnalysis:
    """End-to-end result; sample-rate metadata separates nominal SRC from residual drift."""
    clock_estimate: ClockEstimate
    quality_report: QualityReport
    corrected_recording: np.ndarray | None
    sweep_start_sample: float | None
    deconvolution: SweepDeconvolution | None
    frf: ComplexFrequencyResponse | None
    broadband_snr_report: SweepSnrReport | None = None
    ir_tail_report: IrTailReport | None = None
    frequency_snr_report: FrequencyDependentSnrReport | None = None
    capture_sample_rate_hz: int | None = None
    nominal_capture_to_playback_ratio: float = 1.0

    @property
    def capture_quality_ready(self) -> bool:
        """Whether the capture has a usable, SNR-qualified portion of its FRF.

        Failed frequency bands are excluded from FRF validity rather than
        invalidating the entire broadband capture. The broadband SNR remains
        a whole-sweep diagnostic only, because a band-limited driver naturally
        has less broadband energy. Frequency-band SNR determines FRF validity;
        repeatability and cross-emitter overlap are assessed later.
        """
        if not (
            self.quality_report.accepted
            and self.broadband_snr_report is not None
            and self.frf is not None
            and self.frequency_snr_report is not None
        ):
            return False

        frequencies = np.asarray(self.frf.frequencies_hz, dtype=np.float64)
        transfer = np.asarray(self.frf.transfer, dtype=np.complex128)
        valid = np.asarray(self.frf.valid_bins, dtype=bool)
        if (frequencies.ndim != 1 or len(frequencies) < 3
                or transfer.shape != frequencies.shape
                or valid.shape != frequencies.shape
                or not np.all(np.isfinite(frequencies))
                or np.any(np.diff(frequencies) <= 0)):
            return False

        bands = self.frequency_snr_report.bands
        min_band_snr = float(self.frequency_snr_report.min_snr_db)
        if not bands or not np.isfinite(min_band_snr):
            return False
        previous_high = 0.0
        for band in bands:
            low = float(band.low_hz)
            high = float(band.high_hz)
            snr = float(band.snr_db)
            signal_power = float(band.signal_power)
            noise_power = float(band.noise_power)
            noise_spread = band.noise_spread_db
            if (not isinstance(band.accepted, bool)
                    or not np.isfinite(low) or not np.isfinite(high)
                    or low <= 0 or high <= low or low < previous_high
                    or np.isnan(snr)
                    or not np.isfinite(signal_power) or signal_power < 0
                    or not np.isfinite(noise_power) or noise_power < 0):
                return False
            if band.accepted:
                if (snr < min_band_snr or band.reason is not None
                        or noise_spread is None or not np.isfinite(noise_spread)
                        or noise_spread < 0):
                    return False
            elif not band.reason:
                return False
            previous_high = high

        usable = (
            valid & np.isfinite(frequencies)
            & np.isfinite(transfer.real) & np.isfinite(transfer.imag)
        )
        if np.count_nonzero(usable) < 3:
            return False
        # Every SNR-accepted band must also have enough valid complex FRF
        # bins. Conversely, a rejected band must already have been masked
        # out of the FRF before it can enter a MeasurementSeries.
        for band in bands:
            band_bins = (frequencies >= band.low_hz) & (frequencies < band.high_hz)
            valid_count = int(np.count_nonzero(usable & band_bins))
            if band.accepted and valid_count < 3:
                return False
            if not band.accepted and valid_count:
                return False
        return True

    @property
    def recommendation_ready(self) -> bool:
        """Compatibility alias for capture_quality_ready, not series readiness."""
        return self.capture_quality_ready


def _apply_additional_frf_validity_mask(
    frf: ComplexFrequencyResponse, additional_valid_bins: np.ndarray,
) -> ComplexFrequencyResponse:
    """Apply a later quality mask and keep every FRF representation consistent."""
    if not isinstance(frf, ComplexFrequencyResponse):
        raise TypeError("frf must be a ComplexFrequencyResponse")
    additional = np.asarray(additional_valid_bins)
    base_valid = np.asarray(frf.valid_bins)
    frequencies = np.asarray(frf.frequencies_hz, dtype=np.float64)
    transfer = np.asarray(frf.transfer, dtype=np.complex128)
    magnitude_db = np.asarray(frf.magnitude_db, dtype=np.float64)
    if (additional.dtype != np.bool_ or base_valid.dtype != np.bool_
            or additional.ndim != 1 or additional.shape != base_valid.shape
            or frequencies.shape != base_valid.shape or transfer.shape != base_valid.shape
            or magnitude_db.shape != base_valid.shape):
        raise ValueError("FRF arrays and additional boolean validity mask must have matching shapes")
    valid = base_valid & additional
    masked_transfer = transfer.copy()
    masked_transfer[~valid] = np.nan + 1j * np.nan
    masked_magnitude = magnitude_db.copy()
    masked_magnitude[~valid] = np.nan
    phase = _unwrap_phase_by_valid_runs(masked_transfer, valid)
    return ComplexFrequencyResponse(
        frequencies_hz=frequencies.copy(),
        transfer=masked_transfer,
        magnitude_db=masked_magnitude,
        phase_deg=phase,
        time_origin_samples=frf.time_origin_samples,
        valid_bins=valid.copy(),
    )


def analyze_capture(
    recording: np.ndarray,
    protocol: ProtocolSignal,
    *,
    capture_sample_rate: int | None = None,
    first_marker_search_radius_samples: int = 24_000,
    max_abs_drift_ppm: float = 2_000.0,
    min_marker_peak: float = 0.20,
    max_clipping_fraction: float = 1e-4,
    ir_pre_s: float = 0.075,
    ir_post_s: float = 0.500,
    peak_search_pre_s: float = 0.050,
    peak_search_post_s: float = 0.100,
    fft_length: int | None = None,
    band_guard_fraction: float = 0.02,
    min_broadband_snr_db: float = 20.0,
    min_frequency_band_snr_db: float = 15.0,
) -> CaptureAnalysis:
    """Run marker detection, clock correction, sweep deconvolution and FRF.

    The primary complex FRF is calculated from Y/X over the complete captured
    sweep response, with the playback sweep placed at the fractional sample
    position inferred from the first acoustic reference marker. The deconvolved
    IR remains available as a diagnostic product.

    Input is a mono microphone capture at its native sample rate. If that rate
    differs from the playback protocol rate, a nominal-rate conversion is
    performed first. The two acoustic markers then estimate only the residual
    relative clock drift. The stereo playback protocol must be the exact signal
    used for playback.
    A failed preliminary quality gate returns no FRF and no recommendation-ready
    result. Passing this gate does not imply adequate per-bin SNR or low distortion.
    """
    raw = np.asarray(recording, dtype=np.float64)
    if raw.ndim != 1 or len(raw) == 0 or not np.all(np.isfinite(raw)):
        raise ValueError("recording must be a non-empty finite mono signal")
    protocol.validate()
    if capture_sample_rate is None:
        capture_rate = int(protocol.sample_rate)
    elif (isinstance(capture_sample_rate, bool)
            or not isinstance(capture_sample_rate, (int, np.integer))
            or capture_sample_rate < 8_000):
        raise ValueError("capture_sample_rate must be an integer >= 8000 Hz")
    else:
        capture_rate = int(capture_sample_rate)
    capture_nyquist = capture_rate / 2
    required_capture_band_hz = max(
        protocol.sweep_end_frequency_hz, protocol.marker_end_frequency_hz,
    )
    if required_capture_band_hz >= capture_nyquist * 0.94:
        raise ValueError(
            "protocol sweep and timing-marker bands must remain below 94% "
            "of the native capture Nyquist frequency"
        )
    nominal_ratio = capture_rate / protocol.sample_rate
    nominal_resampled = resample_nominal_sample_rate(
        raw, capture_rate, protocol.sample_rate,
    )
    pre_gap_samples = protocol.sweep_start_sample - protocol.marker_1_sample - protocol.marker_length_samples
    required_pre_gap = int(round((ir_pre_s + 0.025) * protocol.sample_rate))
    required_post_gap = int(round((ir_post_s + 0.025) * protocol.sample_rate))
    if pre_gap_samples < required_pre_gap:
        raise ValueError("pre-marker gap is too short for the requested FRF pre-window")
    if protocol.marker_post_gap_samples < required_post_gap:
        raise ValueError("post-marker gap is too short for the requested FRF response window")
    marker_start = protocol.marker_1_sample
    marker_end = marker_start + protocol.marker_length_samples
    marker_template = protocol.stereo[marker_start:marker_end, 1]
    if len(marker_template) != protocol.marker_length_samples:
        raise ValueError("protocol does not contain a complete reference marker")
    detections = detect_two_markers(
        nominal_resampled,
        marker_template,
        expected_separation_samples=protocol.marker_separation_samples,
        expected_first_marker_sample=protocol.marker_1_sample,
        first_marker_search_radius_samples=first_marker_search_radius_samples,
        max_separation_error_ppm=max_abs_drift_ppm,
    )
    clock = estimate_clock_drift(detections, protocol.marker_separation_samples)
    quality = assess_capture_quality(
        raw,
        clock,
        max_abs_drift_ppm=max_abs_drift_ppm,
        min_marker_peak=min_marker_peak,
        max_clipping_fraction=max_clipping_fraction,
    )
    if not quality.accepted:
        return CaptureAnalysis(
            clock, quality, None, None, None, None,
            capture_sample_rate_hz=capture_rate,
            nominal_capture_to_playback_ratio=nominal_ratio,
        )

    corrected = resample_to_playback_clock(
        nominal_resampled, clock.capture_samples_per_playback_sample
    )
    # Re-detect the first marker after clock correction. This removes the
    # matched-filter bias caused by correlating a playback-clock template
    # against a capture-clock waveform whose time scale is slightly different.
    corrected_detections = detect_two_markers(
        corrected,
        marker_template,
        expected_separation_samples=protocol.marker_separation_samples,
        expected_first_marker_sample=protocol.marker_1_sample,
        first_marker_search_radius_samples=first_marker_search_radius_samples,
    )
    sweep_start = estimate_sweep_start_sample(
        corrected_detections[0], protocol, clock_ratio=1.0
    )
    sweep_length = protocol.sweep_length_samples
    sweep_channel_indices = (
        (0, 1) if protocol.sweep_channel == "both"
        else ((0,) if protocol.sweep_channel == "left" else (1,))
    )
    sweep_window = protocol.stereo[
        protocol.sweep_start_sample:protocol.sweep_start_sample + sweep_length, :
    ]
    excitation = sweep_window[:, sweep_channel_indices[0]]
    if protocol.sweep_channel == "both" and not np.array_equal(sweep_window[:, 0], sweep_window[:, 1]):
        raise ValueError("a stereo group sweep requires identical synchronized excitation on left and right")
    if len(excitation) != sweep_length or not np.any(excitation):
        raise ValueError("protocol does not contain the complete selected sweep")
    deconvolution = deconvolve_log_sweep(
        corrected,
        excitation,
        sample_rate=protocol.sample_rate,
        start_hz=protocol.sweep_start_frequency_hz,
        end_hz=protocol.sweep_end_frequency_hz,
        sweep_start_sample=sweep_start,
        ir_pre_s=ir_pre_s,
        ir_post_s=ir_post_s,
        peak_search_pre_s=peak_search_pre_s,
        peak_search_post_s=peak_search_post_s,
    )
    frf = compute_complex_frf_from_sweep(
        corrected,
        excitation,
        sweep_start,
        sample_rate=protocol.sample_rate,
        pre_s=ir_pre_s,
        post_s=ir_post_s,
        sweep_start_hz=protocol.sweep_start_frequency_hz,
        sweep_end_hz=protocol.sweep_end_frequency_hz,
        fft_length=fft_length,
        band_guard_fraction=band_guard_fraction,
    )
    # Local import avoids a module cycle: quality.py consumes the protocol
    # dataclasses but analyze_capture may use its diagnostic at runtime.
    from .quality import (
        assess_broadband_sweep_snr, assess_frequency_dependent_snr, assess_ir_tail,
    )
    broadband_snr = assess_broadband_sweep_snr(
        corrected,
        protocol,
        sweep_start,
        deconvolution,
        min_snr_db=min_broadband_snr_db,
    )
    ir_tail = assess_ir_tail(deconvolution)
    frequency_snr = assess_frequency_dependent_snr(
        corrected, protocol, sweep_start, deconvolution,
        min_snr_db=min_frequency_band_snr_db,
    )
    # A failed octave band is not evidence that the whole speaker capture is
    # unusable. Remove only its FRF bins; later overlap analysis decides whether
    # enough reliable shared spectrum remains to align this emitter.
    snr_valid_bins = np.zeros(frf.valid_bins.shape, dtype=np.bool_)
    for band in frequency_snr.bands:
        if not band.accepted:
            continue
        band_bins = (
            (frf.frequencies_hz >= band.low_hz)
            & (frf.frequencies_hz < band.high_hz)
            & frf.valid_bins
        )
        if np.count_nonzero(band_bins) >= 3:
            snr_valid_bins |= band_bins
    frf = _apply_additional_frf_validity_mask(frf, snr_valid_bins)
    return CaptureAnalysis(
        clock, quality, corrected, sweep_start, deconvolution, frf,
        broadband_snr, ir_tail, frequency_snr,
        capture_rate, nominal_ratio,
    )
