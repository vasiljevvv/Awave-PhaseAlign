"""Repeatability analysis for independent acoustic measurements."""
from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Sequence
import numpy as np

from .signal_protocol import ComplexFrequencyResponse, ProtocolSignal, SweepDeconvolution



@dataclass(frozen=True)
class EssHarmonicLevel:
    """Observed ESS harmonic-window level relative to the linear IR peak."""
    order: int
    time_offset_s: float
    peak_level_db: float
    rms_level_db: float
    usable_fmax_hz: float
    usable_sweep_fraction: float
    window_sample_count: int


@dataclass(frozen=True)
class EssHarmonicReport:
    """Diagnostic ESS harmonic levels; not a calibrated THD or pass/fail gate."""
    harmonics: tuple[EssHarmonicLevel, ...]
    reasons: tuple[str, ...]
    diagnostic_only: bool = True


def assess_ess_harmonic_levels(
    recording: np.ndarray,
    protocol: ProtocolSignal,
    sweep_start_sample: float,
    deconvolution: SweepDeconvolution,
    *,
    max_order: int = 5,
    window_s: float = 0.010,
    marker_guard_s: float = 0.025,
) -> EssHarmonicReport:
    """Measure pre-linear ESS harmonic windows relative to the linear IR peak.

    For an exponential sweep, harmonic order k is expected approximately
    T*ln(k)/ln(f_end/f_start) before the linear impulse. This reports local
    peak and RMS levels in those windows. It is a screening diagnostic only:
    finite inverse-sweep sidelobes, long linear impulse responses, room noise,
    aliasing and marker leakage can contribute. It is not THD, and it does not
    reject a measurement or establish a universal distortion threshold.
    """
    x = np.asarray(recording, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0 or not np.all(np.isfinite(x)):
        raise ValueError("recording must be a non-empty finite mono signal")
    if not np.isfinite(sweep_start_sample) or sweep_start_sample < 0:
        raise ValueError("sweep_start_sample must be finite and non-negative")
    if protocol.sample_rate != deconvolution.sample_rate:
        raise ValueError("protocol and deconvolution sample rates must match")
    if not isinstance(max_order, (int, np.integer)) or not 2 <= max_order <= 12:
        raise ValueError("max_order must be an integer in [2, 12]")
    if not np.isfinite(window_s) or window_s <= 0:
        raise ValueError("window_s must be finite and positive")
    if not np.isfinite(marker_guard_s) or marker_guard_s < 0:
        raise ValueError("marker_guard_s must be finite and non-negative")
    if (deconvolution.sweep_start_hz != protocol.sweep_start_frequency_hz
            or deconvolution.sweep_end_hz != protocol.sweep_end_frequency_hz):
        raise ValueError("deconvolution sweep band does not match protocol")
    linear_peak = abs(float(deconvolution.peak_value))
    if not np.isfinite(linear_peak) or linear_peak <= 0:
        raise ValueError("linear deconvolution peak must be finite and non-zero")

    from .signal_protocol import _fft_full_convolution

    full_ir = _fft_full_convolution(x, deconvolution.inverse_filter)
    fs = int(protocol.sample_rate)
    sweep_duration = protocol.sweep_length_samples / float(fs)
    log_ratio = float(np.log(protocol.sweep_end_frequency_hz
                             / protocol.sweep_start_frequency_hz))
    half_window = max(2, int(round(window_s * fs / 2.0)))
    marker_guard = int(round(marker_guard_s * fs))
    pre_gap = (
        protocol.sweep_start_sample - protocol.marker_1_sample
        - protocol.marker_length_samples
    )
    marker_end_in_deconvolution = (
        float(sweep_start_sample) - pre_gap
        + protocol.sweep_length_samples - 1
    )
    harmonics = []
    reasons = []
    floor = 1e-15

    for order in range(2, max_order + 1):
        usable_fmax = min(
            protocol.sweep_end_frequency_hz,
            fs / (2.0 * order),
        )
        if usable_fmax <= protocol.sweep_start_frequency_hz:
            reasons.append(f"order {order}: no non-aliased fundamental sweep band")
            continue
        usable_fraction = float(
            np.log(usable_fmax / protocol.sweep_start_frequency_hz) / log_ratio
        )
        offset_s = sweep_duration * float(np.log(order)) / log_ratio
        center = float(deconvolution.detected_peak_sample) - offset_s * fs
        begin = int(np.floor(center)) - half_window
        end = int(np.floor(center)) + half_window + 1
        if begin < 0 or end > len(full_ir):
            reasons.append(f"order {order}: harmonic window is outside the captured convolution")
            continue
        if end >= marker_end_in_deconvolution - marker_guard:
            reasons.append(f"order {order}: harmonic window is too close to or after the reference marker")
            continue
        segment = full_ir[begin:end]
        peak_ratio = float(np.max(np.abs(segment)) / linear_peak)
        rms_ratio = float(np.sqrt(np.mean(segment * segment)) / linear_peak)
        harmonics.append(EssHarmonicLevel(
            order=order,
            time_offset_s=float(offset_s),
            peak_level_db=float(20.0 * np.log10(max(peak_ratio, floor))),
            rms_level_db=float(20.0 * np.log10(max(rms_ratio, floor))),
            usable_fmax_hz=float(usable_fmax),
            usable_sweep_fraction=usable_fraction,
            window_sample_count=len(segment),
        ))

    if not harmonics and not reasons:
        reasons.append("no ESS harmonic windows could be evaluated")
    return EssHarmonicReport(tuple(harmonics), tuple(reasons))


@dataclass(frozen=True)
class RepeatabilityReport:
    frequencies_hz: np.ndarray
    mean_transfer: np.ndarray
    magnitude_std_db: np.ndarray
    phase_std_deg: np.ndarray
    phase_consistency: np.ndarray
    valid_bins: np.ndarray
    measurement_count: int
    valid_bin_count: int
    magnitude_std_p95_db: float
    phase_std_p95_deg: float
    phase_std_max_deg: float
    phase_consistency_p05: float
    accepted: bool
    reasons: tuple[str, ...]


def assess_repeatability(
    responses: Sequence[ComplexFrequencyResponse],
    *,
    band_hz: tuple[float, float] | None = None,
    min_relative_magnitude_db: float = -40.0,
    max_magnitude_std_p95_db: float = 1.0,
    max_phase_std_p95_deg: float = 15.0,
    max_phase_std_max_deg: float = 45.0,
    min_phase_consistency_p05: float = 0.95,
) -> RepeatabilityReport:
    """Compare repeated complex FRFs on their common valid frequency grid.

    The report uses the 95th percentile of magnitude and circular phase
    dispersion, the maximum per-bin phase dispersion, and the 5th percentile
    of phase-vector consistency. Bins more than min_relative_magnitude_db
    below the strongest common response bin are excluded because phase is
    ill-conditioned near deep nulls. The maximum is intended to expose narrow
    localized instability that a global percentile can hide.

    This is a repeatability gate, not classical magnitude-squared coherence.
    It does not replace a noise/SNR or nonlinear-distortion assessment.
    """
    if not isinstance(responses, Sequence) or len(responses) < 2:
        raise ValueError("at least two independent FRF measurements are required")
    thresholds = (
        min_relative_magnitude_db,
        max_magnitude_std_p95_db,
        max_phase_std_p95_deg,
        max_phase_std_max_deg,
        min_phase_consistency_p05,
    )
    if not all(np.isfinite(value) for value in thresholds):
        raise ValueError("repeatability thresholds must be finite")
    if min_relative_magnitude_db > 0:
        raise ValueError("min_relative_magnitude_db must be zero or negative")
    if (max_magnitude_std_p95_db <= 0 or max_phase_std_p95_deg <= 0
            or max_phase_std_max_deg <= 0):
        raise ValueError("dispersion limits must be positive")
    if not (0 < min_phase_consistency_p05 <= 1):
        raise ValueError("min_phase_consistency_p05 must be in (0, 1]")
    if band_hz is not None:
        if (len(band_hz) != 2 or not all(np.isfinite(v) for v in band_hz)
                or band_hz[0] <= 0 or band_hz[1] <= band_hz[0]):
            raise ValueError("band_hz must be a positive increasing (low, high) pair")

    frequencies = np.asarray(responses[0].frequencies_hz, dtype=np.float64)
    if frequencies.ndim != 1 or len(frequencies) < 3 or not np.all(np.isfinite(frequencies)):
        raise ValueError("FRF frequency grid must be a finite one-dimensional array")
    transfer_rows = []
    valid_rows = []
    for index, response in enumerate(responses):
        f = np.asarray(response.frequencies_hz, dtype=np.float64)
        h = np.asarray(response.transfer, dtype=np.complex128)
        valid = np.asarray(response.valid_bins, dtype=bool)
        if f.shape != frequencies.shape or not np.allclose(f, frequencies, rtol=0, atol=1e-9):
            raise ValueError(f"FRF measurement {index} uses an incompatible frequency grid")
        if h.shape != frequencies.shape or valid.shape != frequencies.shape:
            raise ValueError(f"FRF measurement {index} has inconsistent array dimensions")
        transfer_rows.append(h)
        valid_rows.append(valid & np.isfinite(h.real) & np.isfinite(h.imag))

    transfer = np.stack(transfer_rows, axis=0)
    common_valid = np.logical_and.reduce(valid_rows)
    if band_hz is not None:
        common_valid &= (frequencies >= band_hz[0]) & (frequencies <= band_hz[1])
    if not np.any(common_valid):
        raise ValueError("repeated FRFs have no common valid bins in the requested band")

    magnitude_db = 20.0 * np.log10(np.maximum(np.abs(transfer), 1e-15))
    # A bin is phase-usable only when it clears the relative floor in every
    # repeat. Averaging magnitudes first can hide a transient deep null in one
    # capture (especially when the series contains many otherwise clean runs).
    per_repeat_peaks = np.max(
        np.where(common_valid[None, :], magnitude_db, -np.inf), axis=1
    )
    relative_magnitude_db = magnitude_db - per_repeat_peaks[:, None]
    common_valid &= np.all(
        relative_magnitude_db >= min_relative_magnitude_db, axis=0
    )
    if np.count_nonzero(common_valid) < 3:
        raise ValueError("fewer than three usable FRF bins remain after null masking")

    magnitude_std = np.full(len(frequencies), np.nan, dtype=np.float64)
    magnitude_std[common_valid] = np.std(
        magnitude_db[:, common_valid], axis=0, ddof=1
    )

    magnitude = np.abs(transfer)
    phase_vectors = np.zeros_like(transfer, dtype=np.complex128)
    phase_vectors[:, common_valid] = (
        transfer[:, common_valid] / np.maximum(magnitude[:, common_valid], 1e-15)
    )
    consistency = np.full(len(frequencies), np.nan, dtype=np.float64)
    # The magnitude of a mean unit phasor is mathematically bounded by 1;
    # clamp floating-point overshoot so downstream reliability validation
    # receives values in the documented [0, 1] interval.
    consistency[common_valid] = np.clip(
        np.abs(np.mean(phase_vectors[:, common_valid], axis=0)), 0.0, 1.0,
    )
    phase_std = np.full(len(frequencies), np.nan, dtype=np.float64)
    phase_std[common_valid] = np.rad2deg(
        np.sqrt(-2.0 * np.log(np.clip(consistency[common_valid], 1e-12, 1.0)))
    )

    mean_transfer = np.full(len(frequencies), np.nan + 1j * np.nan, dtype=np.complex128)
    mean_transfer[common_valid] = np.mean(transfer[:, common_valid], axis=0)
    mag_p95 = float(np.percentile(magnitude_std[common_valid], 95))
    phase_p95 = float(np.percentile(phase_std[common_valid], 95))
    phase_max = float(np.max(phase_std[common_valid]))
    consistency_p05 = float(np.percentile(consistency[common_valid], 5))

    reasons: list[str] = []
    if mag_p95 > max_magnitude_std_p95_db:
        reasons.append("repeated-measurement magnitude spread exceeds the configured limit")
    if phase_p95 > max_phase_std_p95_deg:
        reasons.append("repeated-measurement phase spread exceeds the configured limit")
    if phase_max > max_phase_std_max_deg:
        reasons.append("localized repeated-measurement phase instability exceeds the configured maximum")
    if consistency_p05 < min_phase_consistency_p05:
        reasons.append("repeated-measurement phase consistency is too low")

    return RepeatabilityReport(
        frequencies_hz=frequencies.copy(),
        mean_transfer=mean_transfer,
        magnitude_std_db=magnitude_std,
        phase_std_deg=phase_std,
        phase_consistency=consistency,
        valid_bins=common_valid,
        measurement_count=len(responses),
        valid_bin_count=int(np.count_nonzero(common_valid)),
        magnitude_std_p95_db=mag_p95,
        phase_std_p95_deg=phase_p95,
        phase_std_max_deg=phase_max,
        phase_consistency_p05=consistency_p05,
        accepted=not reasons,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class SweepSnrReport:
    snr_db: float
    signal_rms: float
    noise_rms: float
    signal_sample_count: int
    noise_sample_count: int
    accepted: bool
    reasons: tuple[str, ...]


def assess_broadband_sweep_snr(
    recording: np.ndarray,
    protocol: ProtocolSignal,
    sweep_start_sample: float,
    deconvolution: SweepDeconvolution,
    *,
    min_snr_db: float = 20.0,
    guard_s: float = 0.025,
    tail_guard_s: float = 0.050,
    min_quiet_window_s: float = 0.050,
) -> SweepSnrReport:
    """Estimate broadband sweep SNR using the quiet gaps around the sweep.

    The signal window is shifted by the measured direct-response delay. Noise
    is estimated from the pre-sweep and post-sweep quiet gaps, excluding guards
    around the reference markers and sweep tail. This is a conservative
    broadband diagnostic only; it is not a frequency-dependent SNR or THD
    measurement and must not be treated as the final full-band quality gate.
    """
    x = np.asarray(recording, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0 or not np.all(np.isfinite(x)):
        raise ValueError("recording must be a non-empty finite mono signal")
    if not np.isfinite(sweep_start_sample) or sweep_start_sample < 0:
        raise ValueError("sweep_start_sample must be finite and non-negative")
    if not np.isfinite(min_snr_db):
        raise ValueError("min_snr_db must be finite")
    if (not np.isfinite(guard_s) or guard_s < 0
            or not np.isfinite(tail_guard_s) or tail_guard_s < 0
            or not np.isfinite(min_quiet_window_s) or min_quiet_window_s <= 0):
        raise ValueError("guard and quiet-window durations are invalid")
    sample_rate = int(protocol.sample_rate)
    sweep_length = int(protocol.sweep_length_samples)
    pre_gap_samples = int(protocol.sweep_start_sample - protocol.marker_1_sample
                          - protocol.marker_length_samples)
    post_gap_samples = int(protocol.marker_post_gap_samples)
    if (sample_rate <= 0 or sweep_length <= 0
            or pre_gap_samples <= 0 or post_gap_samples <= 0):
        raise ValueError("protocol timing metadata is invalid")

    if protocol.sample_rate != deconvolution.sample_rate:
        raise ValueError("protocol and deconvolution sample rates must match")
    if (deconvolution.sweep_start_hz != protocol.sweep_start_frequency_hz
            or deconvolution.sweep_end_hz != protocol.sweep_end_frequency_hz):
        raise ValueError("deconvolution sweep band does not match protocol")
    if (not np.isfinite(deconvolution.detected_peak_sample)
            or not np.isfinite(deconvolution.expected_linear_peak_sample)):
        raise ValueError("deconvolution peak positions must be finite")
    measured_delay = (
        float(deconvolution.detected_peak_sample)
        - float(deconvolution.expected_linear_peak_sample)
    )
    signal_start = int(round(sweep_start_sample + measured_delay))
    signal_end = signal_start + sweep_length
    if signal_start < 0 or signal_end > len(x):
        raise ValueError("recording does not contain the full delayed sweep response")
    signal_segment = x[signal_start:signal_end]
    signal_power = float(np.mean(signal_segment * signal_segment))

    guard = int(round(guard_s * sample_rate))
    tail_guard = int(round(tail_guard_s * sample_rate))
    min_quiet = int(round(min_quiet_window_s * sample_rate))
    sweep_start = int(round(sweep_start_sample))
    pre_start = max(0, sweep_start - pre_gap_samples + guard)
    pre_end = max(0, sweep_start - guard)
    post_start = max(0, signal_end + tail_guard)
    post_end = min(len(x), sweep_start + sweep_length + post_gap_samples - guard)

    quiet_parts = []
    if pre_end - pre_start >= min_quiet:
        quiet_parts.append(x[pre_start:pre_end])
    if post_end - post_start >= min_quiet:
        quiet_parts.append(x[post_start:post_end])
    if not quiet_parts:
        return SweepSnrReport(
            snr_db=float("-inf"), signal_rms=float(np.sqrt(signal_power)),
            noise_rms=float("nan"), signal_sample_count=len(signal_segment),
            noise_sample_count=0, accepted=False,
            reasons=("insufficient quiet audio before/after sweep to estimate noise",),
        )

    noise_segment = np.concatenate(quiet_parts)
    noise_power = float(np.mean(noise_segment * noise_segment))
    signal_rms = float(np.sqrt(max(signal_power, 0.0)))
    noise_rms = float(np.sqrt(max(noise_power, 0.0)))
    if noise_power <= 1e-30:
        snr_db = float("inf") if signal_power > 1e-30 else float("-inf")
    else:
        net_signal_power = max(signal_power - noise_power, 0.0)
        snr_db = 10.0 * np.log10(max(net_signal_power, 1e-30) / noise_power)

    reasons = []
    if snr_db < min_snr_db:
        reasons.append("broadband sweep SNR is below the configured minimum")
    return SweepSnrReport(
        snr_db=float(snr_db),
        signal_rms=signal_rms,
        noise_rms=noise_rms,
        signal_sample_count=len(signal_segment),
        noise_sample_count=len(noise_segment),
        accepted=not reasons,
        reasons=tuple(reasons),
    )


@dataclass
class MeasurementSeries:
    """In-memory collection of repeated FRFs for one unchanged DSP setup."""
    speaker_id: str
    required_repeats: int = 3
    responses: list[ComplexFrequencyResponse] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.speaker_id, str) or not self.speaker_id.strip():
            raise ValueError("speaker_id must be a non-empty string")
        if (not isinstance(self.required_repeats, int)
                or isinstance(self.required_repeats, bool)
                or self.required_repeats < 2):
            raise ValueError("required_repeats must be an integer of at least 2")
        if len(self.responses) > self.required_repeats:
            raise ValueError("responses cannot exceed required_repeats")

    @property
    def complete(self) -> bool:
        return len(self.responses) == self.required_repeats

    @property
    def remaining_repeats(self) -> int:
        return self.required_repeats - len(self.responses)

    def add(self, response: ComplexFrequencyResponse) -> None:
        if self.complete:
            raise RuntimeError("measurement series already contains all required repeats")
        if self.responses:
            reference_grid = np.asarray(self.responses[0].frequencies_hz, dtype=np.float64)
            candidate_grid = np.asarray(response.frequencies_hz, dtype=np.float64)
            if (candidate_grid.shape != reference_grid.shape
                    or not np.allclose(candidate_grid, reference_grid, rtol=0, atol=1e-9)):
                raise ValueError("repeat measurement uses an incompatible frequency grid")
        # Snapshot all arrays so a caller cannot mutate an accepted repeat
        # through the original CaptureAnalysis after it enters the series.
        # The stored arrays are also read-only when exposed in a result snapshot.
        def immutable_snapshot(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
            source = np.asarray(values, dtype=dtype)
            # Immutable bytes backing prevents callers from re-enabling writes
            # with ndarray.setflags(write=True).
            return np.frombuffer(
                source.tobytes(order="C"), dtype=np.dtype(dtype)
            ).reshape(source.shape)

        frequencies = immutable_snapshot(response.frequencies_hz, np.float64)
        transfer = immutable_snapshot(response.transfer, np.complex128)
        magnitude_db = immutable_snapshot(response.magnitude_db, np.float64)
        phase_deg = immutable_snapshot(response.phase_deg, np.float64)
        valid_bins = immutable_snapshot(response.valid_bins, np.bool_)
        self.responses.append(ComplexFrequencyResponse(
            frequencies_hz=frequencies,
            transfer=transfer,
            magnitude_db=magnitude_db,
            phase_deg=phase_deg,
            time_origin_samples=float(response.time_origin_samples),
            valid_bins=valid_bins,
        ))

    def assess(self, **kwargs) -> RepeatabilityReport:
        if not self.complete:
            raise RuntimeError(
                f"repeat series is incomplete: {len(self.responses)}/{self.required_repeats}"
            )
        return assess_repeatability(self.responses, **kwargs)



@dataclass(frozen=True)
class IrTailReport:
    """Descriptive diagnostic for energy remaining at the end of the IR window.

    This report deliberately has no pass/fail threshold: a suitable truncation
    limit depends on the room, vehicle, driver band and intended analysis.
    """
    tail_duration_s: float
    tail_energy_fraction: float
    tail_peak_relative_db: float
    post_peak_energy: float
    post_peak_sample_count: int


def assess_ir_tail(
    deconvolution: SweepDeconvolution,
    *,
    tail_fraction: float = 0.10,
) -> IrTailReport:
    """Quantify late energy in the final fraction of the post-peak IR window.

    The metric is a warning signal for possible response-window truncation,
    not a reverberation-time estimate and not an automatic quality gate.
    """
    ir = np.asarray(deconvolution.impulse_response, dtype=np.float64)
    if ir.ndim != 1 or len(ir) < 3 or not np.all(np.isfinite(ir)):
        raise ValueError("impulse response must be a finite one-dimensional array")
    if (not np.isfinite(deconvolution.detected_peak_sample)
            or not np.isfinite(deconvolution.ir_start_sample)):
        raise ValueError("IR time positions must be finite")
    if not np.isfinite(deconvolution.sample_rate) or deconvolution.sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not np.isfinite(tail_fraction) or not (0 < tail_fraction <= 0.5):
        raise ValueError("tail_fraction must be in (0, 0.5]")

    peak_index = int(round(
        deconvolution.detected_peak_sample - deconvolution.ir_start_sample
    ))
    if peak_index < 0 or peak_index >= len(ir) - 1:
        raise ValueError("detected IR peak lies outside the usable IR window")
    post_peak = ir[peak_index:]
    energy = float(np.dot(post_peak, post_peak))
    if not np.isfinite(energy) or energy <= 1e-30:
        raise ValueError("post-peak IR has negligible energy")

    tail_count = max(1, int(np.ceil(len(post_peak) * tail_fraction)))
    tail = post_peak[-tail_count:]
    tail_energy = float(np.dot(tail, tail))
    peak_amplitude = float(np.max(np.abs(post_peak)))
    tail_peak = float(np.max(np.abs(tail)))
    relative = max(tail_peak / max(peak_amplitude, 1e-15), 1e-15)
    return IrTailReport(
        tail_duration_s=tail_count / float(deconvolution.sample_rate),
        tail_energy_fraction=float(np.clip(tail_energy / energy, 0.0, 1.0)),
        tail_peak_relative_db=float(20.0 * np.log10(relative)),
        post_peak_energy=energy,
        post_peak_sample_count=len(post_peak),
    )


@dataclass(frozen=True)
class FrequencyBandSnr:
    low_hz: float
    high_hz: float
    snr_db: float
    signal_power: float
    noise_power: float
    accepted: bool
    reason: str | None = None
    noise_spread_db: float | None = None


@dataclass(frozen=True)
class FrequencyDependentSnrReport:
    bands: tuple[FrequencyBandSnr, ...]
    accepted: bool
    min_snr_db: float
    reasons: tuple[str, ...]


def _one_sided_periodogram(
    samples: np.ndarray,
    sample_rate: int,
    fft_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a Hann-windowed one-sided PSD in signal-units squared per Hz."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or len(x) < 8 or not np.all(np.isfinite(x)):
        raise ValueError("periodogram input must be a finite vector of at least 8 samples")
    if fft_length < len(x):
        raise ValueError("periodogram FFT length cannot be shorter than its input")
    window = np.hanning(len(x))
    window_power = float(np.dot(window, window))
    if window_power <= 0:
        raise ValueError("periodogram window has negligible energy")
    spectrum = np.fft.rfft(x * window, n=fft_length)
    psd = np.abs(spectrum) ** 2 / (float(sample_rate) * window_power)
    if fft_length % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    frequencies = np.fft.rfftfreq(fft_length, d=1.0 / sample_rate)
    return frequencies, psd


def assess_frequency_dependent_snr(
    recording: np.ndarray,
    protocol: ProtocolSignal,
    sweep_start_sample: float,
    deconvolution: SweepDeconvolution,
    *,
    bands_hz: Sequence[tuple[float, float]] | None = None,
    min_snr_db: float = 15.0,
    guard_s: float = 0.025,
    tail_guard_s: float = 0.050,
    max_noise_spread_db: float = 6.0,
) -> FrequencyDependentSnrReport:
    """Estimate sweep SNR in broad frequency bands using quiet gaps as noise.

    Each band's signal PSD is estimated over the complete delayed sweep response.
    Noise PSD is estimated independently from usable pre/post quiet windows.
    Bands too narrow for the available quiet-window duration are rejected rather
    than assigned a misleading zero-padded frequency resolution.

    This is a band-integrated diagnostic, not per-bin coherence or a THD test.
    When both pre- and post-sweep quiet windows are usable, their band powers
    are compared. A large discrepancy is treated as non-stationary background
    and rejects that band rather than hiding the discrepancy in an average.
    """
    x = np.asarray(recording, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0 or not np.all(np.isfinite(x)):
        raise ValueError("recording must be a non-empty finite mono signal")
    if not np.isfinite(sweep_start_sample) or sweep_start_sample < 0:
        raise ValueError("sweep_start_sample must be finite and non-negative")
    if not np.isfinite(min_snr_db):
        raise ValueError("min_snr_db must be finite")
    if (not np.isfinite(guard_s) or guard_s < 0
            or not np.isfinite(tail_guard_s) or tail_guard_s < 0):
        raise ValueError("guard durations must be finite and non-negative")
    if not np.isfinite(max_noise_spread_db) or max_noise_spread_db <= 0:
        raise ValueError("max_noise_spread_db must be finite and positive")

    if bands_hz is None:
        band_start = float(protocol.sweep_start_frequency_hz)
        band_end = min(20_000.0, float(protocol.sweep_end_frequency_hz), protocol.sample_rate / 2)
        edges = [band_start]
        while edges[-1] < band_end:
            edges.append(min(edges[-1] * 2.0, band_end))
        bands = tuple((edges[i], edges[i + 1]) for i in range(len(edges) - 1))
    else:
        bands = tuple((float(low), float(high)) for low, high in bands_hz)
    if not bands:
        raise ValueError("at least one frequency band is required")
    previous_high = 0.0
    for low, high in bands:
        if (not np.isfinite(low) or not np.isfinite(high)
                or low <= 0 or high <= low or low < previous_high
                or high > protocol.sample_rate / 2
                or low < protocol.sweep_start_frequency_hz
                or high > protocol.sweep_end_frequency_hz):
            raise ValueError("frequency bands must be finite, ordered, non-overlapping and below Nyquist")
        previous_high = high

    fs = int(protocol.sample_rate)
    sweep_length = int(protocol.sweep_length_samples)
    pre_gap_samples = int(
        protocol.sweep_start_sample - protocol.marker_1_sample
        - protocol.marker_length_samples
    )
    post_gap_samples = int(protocol.marker_post_gap_samples)

    if protocol.sample_rate != deconvolution.sample_rate:
        raise ValueError("protocol and deconvolution sample rates must match")
    if (deconvolution.sweep_start_hz != protocol.sweep_start_frequency_hz
            or deconvolution.sweep_end_hz != protocol.sweep_end_frequency_hz):
        raise ValueError("deconvolution sweep band does not match protocol")
    if (not np.isfinite(deconvolution.detected_peak_sample)
            or not np.isfinite(deconvolution.expected_linear_peak_sample)):
        raise ValueError("deconvolution peak positions must be finite")
    measured_delay = (
        float(deconvolution.detected_peak_sample)
        - float(deconvolution.expected_linear_peak_sample)
    )
    signal_start = int(round(sweep_start_sample + measured_delay))
    signal_end = signal_start + sweep_length
    if signal_start < 0 or signal_end > len(x):
        raise ValueError("recording does not contain the full delayed sweep response")
    guard = int(round(guard_s * fs))
    tail_guard = int(round(tail_guard_s * fs))
    sweep_start = int(round(sweep_start_sample))
    pre_start = max(0, sweep_start - pre_gap_samples + guard)
    pre_end = max(0, sweep_start - guard)
    post_start = max(0, signal_end + tail_guard)
    post_end = min(len(x), sweep_start + sweep_length + post_gap_samples - guard)
    quiet = [
        x[a:b] for a, b in ((pre_start, pre_end), (post_start, post_end))
        if b - a >= 8
    ]
    if not quiet:
        failed = tuple(FrequencyBandSnr(
            low, high, float("-inf"), 0.0, 0.0, False,
            "no usable quiet windows for frequency-dependent noise estimate",
        ) for low, high in bands)
        return FrequencyDependentSnrReport(
            bands=failed, accepted=False, min_snr_db=float(min_snr_db),
            reasons=tuple(f"{low:g}-{high:g} Hz: no usable quiet windows" for low, high in bands),
        )

    signal_segment = x[signal_start:signal_end]
    fft_length = 1 << (max(len(signal_segment), *(len(q) for q in quiet)) - 1).bit_length()
    frequencies, signal_psd = _one_sided_periodogram(signal_segment, fs, fft_length)
    quiet_psds = []
    quiet_durations = []
    for segment in quiet:
        qf, qp = _one_sided_periodogram(segment, fs, fft_length)
        quiet_psds.append(qp)
        quiet_durations.append(len(segment) / fs)
    df = fs / fft_length

    reports: list[FrequencyBandSnr] = []
    for low, high in bands:
        mask = (frequencies >= low) & (frequencies < high)
        if np.count_nonzero(mask) < 2:
            reports.append(FrequencyBandSnr(
                low, high, float("-inf"), 0.0, 0.0, False,
                "frequency band contains fewer than two FFT bins",
            ))
            continue
        usable_noise = [
            index for index, duration in enumerate(quiet_durations)
            if duration * (high - low) >= 2.0
        ]
        if not usable_noise:
            reports.append(FrequencyBandSnr(
                low, high, float("-inf"), 0.0, 0.0, False,
                "quiet window is too short to resolve this frequency-band width",
            ))
            continue
        band_signal = float(np.sum(signal_psd[mask]) * df)
        quiet_band_powers = [
            float(np.sum(quiet_psds[index][mask]) * df)
            for index in usable_noise
        ]
        band_noise = float(np.mean(quiet_band_powers))
        noise_spread_db = None
        if len(usable_noise) >= 2:
            # Compare every equal-duration segment, not only the first slice.
            # A transient or changing background late in a long post-gap must
            # not be hidden by an otherwise quiet initial segment.
            stationarity_samples = min(len(quiet[index]) for index in usable_noise)
            stationarity_fft = 1 << (stationarity_samples - 1).bit_length()
            stationarity_frequencies = np.fft.rfftfreq(
                stationarity_fft, d=1.0 / fs
            )
            stationarity_mask = (
                (stationarity_frequencies >= low)
                & (stationarity_frequencies < high)
            )
            stationarity_powers = []
            for index in usable_noise:
                segment = quiet[index]
                segment_count = len(segment) // stationarity_samples
                for segment_index in range(segment_count):
                    begin = segment_index * stationarity_samples
                    chunk = segment[begin:begin + stationarity_samples]
                    _, stationarity_psd = _one_sided_periodogram(
                        chunk, fs, stationarity_fft
                    )
                    stationarity_powers.append(float(
                        np.sum(stationarity_psd[stationarity_mask])
                        * (fs / stationarity_fft)
                    ))
            # Quantiles reduce sensitivity to one stochastic periodogram
            # outlier while still detecting sustained changes across segments.
            lower = float(np.percentile(stationarity_powers, 10))
            upper = float(np.percentile(stationarity_powers, 90))
            if lower <= 1e-30:
                noise_spread_db = float('inf') if upper > 1e-30 else 0.0
            else:
                noise_spread_db = float(10.0 * np.log10(upper / lower))
        net_signal = max(band_signal - band_noise, 0.0)
        if band_noise <= 1e-30:
            snr = float('inf') if band_signal > 1e-30 else float('-inf')
        else:
            snr = float(10.0 * np.log10(max(net_signal, 1e-30) / band_noise))
        reasons_for_band = []
        if snr < min_snr_db:
            reasons_for_band.append('frequency-band SNR is below the configured minimum')
        if noise_spread_db is None:
            reasons_for_band.append('noise stationarity cannot be checked with fewer than two usable quiet windows')
        elif noise_spread_db > max_noise_spread_db:
            reasons_for_band.append('pre/post quiet-window noise differs beyond the stationarity limit')
        accepted = not reasons_for_band
        reason = '; '.join(reasons_for_band) if reasons_for_band else None
        reports.append(FrequencyBandSnr(
            low, high, snr, band_signal, band_noise, accepted, reason, noise_spread_db,
        ))

    reasons = tuple(
        f"{band.low_hz:g}-{band.high_hz:g} Hz: {band.reason}"
        for band in reports if not band.accepted
    )
    return FrequencyDependentSnrReport(
        bands=tuple(reports),
        accepted=not reasons,
        min_snr_db=float(min_snr_db),
        reasons=reasons,
    )
