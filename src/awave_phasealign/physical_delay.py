"""Microphone-derived absolute delay calculation for Awave A10D.

All seven arrival times are measured against the same acoustic timing marker.
No manually entered speaker distances are required. Geometry may be used as an
optional diagnostic elsewhere, but it is not an input to this calculation.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math
import numpy as np

from .summation_context import SummationMeasurementContext
from .microphone_position import (
    MicrophonePositionAssessment,
    assess_microphone_position_drift,
)


A10D_MAX_DELAY_MS = 15.0


def _analytic_envelope(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return a zero-phase analytic-signal envelope with reduced edge wrap.

    Sub-sample threshold interpolation improves numerical resolution, but
    waveform bandwidth, reflections, SNR and threshold choice still determine
    physical timing bias.
    """
    values = np.asarray(signal, dtype=np.float64)
    padding = min(len(values) // 2, max(64, int(round(0.020 * sample_rate))))
    padded = np.pad(values, (padding, padding), mode="reflect")
    count = len(padded)
    spectrum = np.fft.fft(padded)
    hilbert_mask = np.zeros(count, dtype=np.float64)
    hilbert_mask[0] = 1.0
    if count % 2 == 0:
        hilbert_mask[count // 2] = 1.0
        hilbert_mask[1:count // 2] = 2.0
    else:
        hilbert_mask[1:(count + 1) // 2] = 2.0
    return np.abs(np.fft.ifft(spectrum * hilbert_mask)[padding:-padding])


@dataclass(frozen=True)
class PhysicalDelaySolution:
    target_delays_ms: tuple[float, ...]
    relative_arrival_ms: tuple[float, ...]
    geometry_residual_ms: tuple[float, ...] | None
    common_offset_ms: float
    reference_emitter_index: int
    participating_emitter_indices: tuple[int, ...]
    sound_speed_m_s: float | None
    geometry_tolerance_ms: float | None
    arrival_uncertainty_ms: tuple[float, ...] = ()
    measurement_count: int = 0
    method: str = "microphone_arrival"
    source_dsp_state_fingerprint: str | None = None
    microphone_position_assessment: MicrophonePositionAssessment | None = None


def arrival_latency_from_capture(
    analysis,
    *,
    relative_threshold: float = 0.01,
    noise_sigma: float = 8.0,
    hold_duration_ms: float = 0.20,
) -> float:
    """Estimate the first sustained acoustic arrival in a quality-approved sweep IR.

    The strongest deconvolved peak is not assumed to be the direct arrival:
    the earliest sustained IR energy above both a pre-arrival noise bound and
    1% of the response peak is used. This is a conservative onset estimate,
    not a substitute for checking repeatability across independent captures.
    The returned latency is relative to the expected linear sweep peak and
    therefore includes the currently applied DSP delay.
    """
    if not bool(getattr(analysis, "capture_quality_ready", False)):
        raise ValueError("capture has not passed the single-capture quality gates")
    quality = getattr(analysis, "quality_report", None)
    if quality is None or getattr(quality, "accepted", False) is not True:
        raise ValueError("capture quality report is not accepted")
    deconvolution = getattr(analysis, "deconvolution", None)
    if deconvolution is None:
        raise ValueError("capture does not contain a deconvolved impulse response")

    try:
        impulse = np.asarray(deconvolution.impulse_response, dtype=np.float64)
        sample_rate = int(deconvolution.sample_rate)
        ir_start = float(deconvolution.ir_start_sample)
        expected_peak = float(deconvolution.expected_linear_peak_sample)
        detected_peak = float(deconvolution.detected_peak_sample)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("deconvolution is missing valid timing or impulse-response data") from exc
    if (impulse.ndim != 1 or len(impulse) < 64 or sample_rate < 8_000
            or not np.all(np.isfinite(impulse))
            or not all(math.isfinite(v) for v in (ir_start, expected_peak, detected_peak))):
        raise ValueError("deconvolved impulse response or timing metadata is invalid")
    for name, value in (
        ("relative_threshold", relative_threshold),
        ("noise_sigma", noise_sigma),
        ("hold_duration_ms", hold_duration_ms),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if not (0 < relative_threshold < 0.25 and noise_sigma >= 3 and 0 < hold_duration_ms <= 2):
        raise ValueError("arrival detector thresholds are outside their supported range")

    peak_position = detected_peak - ir_start
    peak_index = int(round(peak_position))
    if not (32 <= peak_index < len(impulse) - 16):
        raise ValueError("detected response peak is outside the stored impulse-response window")
    peak_amplitude = float(np.max(np.abs(impulse)))
    if not math.isfinite(peak_amplitude) or peak_amplitude <= 0:
        raise ValueError("impulse response has no measurable peak")

    # The final 20 ms before the strongest peak are excluded from the noise
    # estimate so an early direct arrival is not mistaken for background noise.
    noise_end = peak_index - int(round(0.020 * sample_rate))
    noise_start = peak_index - int(round(0.060 * sample_rate))
    if noise_start < 0 or noise_end - noise_start < max(32, int(0.005 * sample_rate)):
        raise ValueError("impulse response does not contain enough pre-arrival noise for onset detection")
    pre = impulse[noise_start:noise_end]
    pre_median = float(np.median(pre))
    robust_noise = float(np.median(np.abs(pre - pre_median))) * 1.4826
    threshold = max(noise_sigma * robust_noise, relative_threshold * peak_amplitude)
    if not math.isfinite(threshold) or threshold >= peak_amplitude:
        raise ValueError("pre-arrival noise floor is too high to identify a direct arrival")

    # A Hilbert envelope avoids carrier-cycle quantization. The sustained-run
    # gate still rejects isolated spikes.
    envelope = _analytic_envelope(impulse, sample_rate)
    envelope_peak = float(np.max(envelope))
    if not math.isfinite(envelope_peak) or envelope_peak <= 0:
        raise ValueError("impulse response has no measurable analytic envelope")
    pre_envelope = envelope[noise_start:noise_end]
    envelope_median = float(np.median(pre_envelope))
    envelope_noise = float(np.median(np.abs(pre_envelope - envelope_median))) * 1.4826
    threshold = max(noise_sigma * envelope_noise, relative_threshold * envelope_peak)
    if not math.isfinite(threshold) or threshold >= envelope_peak:
        raise ValueError("pre-arrival noise floor is too high to identify a direct arrival")

    hold = max(1, int(round((hold_duration_ms / 1000.0) * sample_rate)))
    above = envelope >= threshold
    if len(above) < hold:
        raise ValueError("impulse response is too short for sustained-arrival detection")
    runs = np.convolve(above.astype(np.int32), np.ones(hold, dtype=np.int32), mode="valid")
    candidates = np.flatnonzero(runs == hold)
    if not len(candidates):
        raise ValueError("no sustained direct-arrival energy was found above the measured noise floor")
    onset_index = int(candidates[0])
    if onset_index >= peak_index:
        raise ValueError("detected acoustic onset does not precede the response peak")

    # Interpolate the zero-phase envelope threshold crossing to a fractional
    # sample. This does not remove waveform-dependent onset bias.
    onset_position = float(onset_index)
    if onset_index > 0:
        previous = float(envelope[onset_index - 1])
        current = float(envelope[onset_index])
        if current > previous:
            fraction = (threshold - previous) / (current - previous)
            onset_position = onset_index - 1 + float(np.clip(fraction, 0.0, 1.0))
    arrival_sample = ir_start + onset_position
    return float((arrival_sample - expected_peak) * 1000.0 / sample_rate)


def derive_acoustic_delay_targets_from_sessions(
    sessions,
    current_delay_ms,
    *,
    max_relative_uncertainty_ms: float,
) -> PhysicalDelaySolution:
    """Build the seven-emitter arrival matrix from seven accepted measurement sessions."""
    session_items = tuple(sessions)
    expected_groups = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    if len(session_items) != 7:
        raise ValueError("physical delay calculation requires exactly seven emitter sessions")
    rows = []
    common_context = None
    common_summation_context = None
    common_dsp_fingerprint = None
    repeat_counts = set()
    position_contexts = []
    for index, (session, expected_group) in enumerate(zip(session_items, expected_groups)):
        if getattr(session, "channel_group", None) != expected_group:
            raise ValueError(
                f"session {index} must represent A10D physical output group {expected_group}"
            )
        context = getattr(session, "system_context_fingerprint", None)
        summation_context = getattr(session, "summation_context", None)
        if not isinstance(summation_context, SummationMeasurementContext):
            raise ValueError(
                "all seven sessions must carry a complete SummationMeasurementContext; "
                "a system fingerprint alone cannot prove a shared microphone/timebase"
            )
        dsp_fingerprint = summation_context.dsp_state_fingerprint
        if not isinstance(dsp_fingerprint, str) or not dsp_fingerprint.strip():
            raise ValueError("all seven sessions must carry the DSP-state fingerprint used for measurement")
        if common_dsp_fingerprint is None:
            common_dsp_fingerprint = dsp_fingerprint
        elif dsp_fingerprint != common_dsp_fingerprint:
            raise ValueError("seven emitter sessions were measured with different DSP-state fingerprints")
        if not isinstance(context, str) or not context.strip():
            raise ValueError("all seven sessions must share a confirmed system_context_fingerprint")
        if context != summation_context.system_context_fingerprint:
            raise ValueError(
                f"session {index} system_context_fingerprint does not match its full summation context"
            )
        if common_context is None:
            common_context = context
        elif context != common_context:
            raise ValueError("seven emitter sessions do not share the same system measurement context")
        position_contexts.append(summation_context)
        if common_summation_context is None:
            common_summation_context = summation_context
        elif any(
            getattr(summation_context, field.name) != getattr(common_summation_context, field.name)
            for field in fields(SummationMeasurementContext)
            if field.name not in {"microphone_position_offset_mm", "microphone_position_orientation_deg"}
        ):
            differing = next(
                field.name
                for field in fields(SummationMeasurementContext)
                if field.name not in {"microphone_position_offset_mm", "microphone_position_orientation_deg"}
                and getattr(summation_context, field.name)
                != getattr(common_summation_context, field.name)
            )
            raise ValueError(
                "seven emitter sessions do not share identical summation/timebase conditions; "
                f"{differing} differs"
            )
        arrivals = tuple(getattr(session, "arrival_times_ms", ()))
        responses = tuple(getattr(session, "responses", ()))
        if len(arrivals) < 3 or len(arrivals) != len(responses):
            raise ValueError("each emitter requires at least three accepted captures with matching arrival data")
        repeatability = getattr(session, "repeatability_result", None)
        if repeatability is None or getattr(repeatability, "accepted", False) is not True:
            raise ValueError(f"emitter session {index} has not passed the measured FRF repeatability gate")
        if any(value is None or isinstance(value, bool)
               or not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in arrivals):
            raise ValueError(f"emitter session {index} contains a capture without a valid acoustic arrival")
        rows.append(tuple(float(value) for value in arrivals))
        repeat_counts.add(len(arrivals))
    if len(repeat_counts) != 1:
        raise ValueError("all seven emitters must have the same number of accepted repeated captures")
    position_assessment = assess_microphone_position_drift(tuple(position_contexts))
    return derive_acoustic_delay_targets(
        np.asarray(rows, dtype=np.float64),
        current_delay_ms,
        max_relative_uncertainty_ms=max_relative_uncertainty_ms,
        source_dsp_state_fingerprint=common_dsp_fingerprint,
        microphone_position_uncertainty_ms=position_assessment.relative_path_uncertainty_ms,
        microphone_position_assessment=position_assessment,
    )


def derive_acoustic_delay_targets(
    repeated_arrival_times_ms,
    current_delay_ms,
    *,
    participating_emitter_indices: tuple[int, ...] = tuple(range(7)),
    reference_emitter_index: int = 1,
    max_relative_uncertainty_ms: float,
    max_delay_ms: float = A10D_MAX_DELAY_MS,
    source_dsp_state_fingerprint: str | None = None,
    microphone_position_uncertainty_ms: float | None = 0.0,
    microphone_position_assessment: MicrophonePositionAssessment | None = None,
) -> PhysicalDelaySolution:
    """Derive A10D delays from repeated microphone arrival measurements.

    Input shape is (7 emitters, N repeated captures), N >= 3. Each value is
    the first sustained impulse-response arrival relative to the same right-CDT
    acoustic marker; current DSP delay is included. Per-emitter medians reject
    isolated outliers. The conservative relative uncertainty is the sum of
    each emitter's maximum deviation from its median and the reference's
    deviation. No geometric distance or sound-speed assumption is used.
    """
    samples = np.asarray(repeated_arrival_times_ms, dtype=np.float64)
    current = np.asarray(current_delay_ms, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[0] != 7 or samples.shape[1] < 3:
        raise ValueError("repeated_arrival_times_ms must have shape (7, N), with N >= 3")
    if current.shape != (7,) or not np.all(np.isfinite(current)) or np.any(current < 0) or np.any(current > A10D_MAX_DELAY_MS):
        raise ValueError("all seven current A10D delays must be finite and within 0..15 ms")
    if not np.all(np.isfinite(samples)):
        raise ValueError("all repeated acoustic arrival measurements must be finite")
    if not isinstance(participating_emitter_indices, tuple) or participating_emitter_indices != tuple(range(7)):
        raise ValueError("microphone physical-delay baseline requires all seven emitters in canonical order")
    if type(reference_emitter_index) is not int or reference_emitter_index != 1:
        raise ValueError("right CDT emitter index 1 must remain the timing reference")
    for name, value in (("max_relative_uncertainty_ms", max_relative_uncertainty_ms), ("max_delay_ms", max_delay_ms)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if max_relative_uncertainty_ms <= 0 or not math.isclose(float(max_delay_ms), A10D_MAX_DELAY_MS, rel_tol=0, abs_tol=1e-12):
        raise ValueError("uncertainty limit must be positive and A10D delay range is fixed at 0..15 ms")
    if microphone_position_uncertainty_ms is not None and (
        isinstance(microphone_position_uncertainty_ms, bool)
        or not isinstance(microphone_position_uncertainty_ms, (int, float))
        or not math.isfinite(microphone_position_uncertainty_ms)
        or microphone_position_uncertainty_ms < 0
    ):
        raise ValueError("microphone_position_uncertainty_ms must be None or finite and non-negative")
    if microphone_position_assessment is not None and not isinstance(
        microphone_position_assessment, MicrophonePositionAssessment
    ):
        raise TypeError("microphone_position_assessment must be a MicrophonePositionAssessment")
    if microphone_position_assessment is not None and (
        microphone_position_assessment.relative_path_uncertainty_ms != microphone_position_uncertainty_ms
    ):
        raise ValueError("microphone position assessment and uncertainty value disagree")

    # Remove the already-applied DSP delays before comparing acoustic paths.
    acoustic_paths = samples - current[:, None]
    medians = np.median(acoustic_paths, axis=1)
    deviations = np.max(np.abs(acoustic_paths - medians[:, None]), axis=1)
    reference_deviation = float(deviations[reference_emitter_index])
    relative_uncertainty = deviations + reference_deviation
    if microphone_position_uncertainty_ms is not None:
        relative_uncertainty += float(microphone_position_uncertainty_ms)
    relative_uncertainty[reference_emitter_index] = 0.0
    if np.any(relative_uncertainty > float(max_relative_uncertainty_ms) + 1e-12):
        worst = float(np.max(relative_uncertainty))
        raise ValueError(
            "arrival repeatability is insufficient for physical delay calculation: "
            f"worst relative uncertainty {worst:.6f} ms exceeds "
            f"{float(max_relative_uncertainty_ms):.6f} ms"
        )

    relative = medians - medians[reference_emitter_index]
    raw_targets = current[reference_emitter_index] - relative
    lower_common = max(0.0, max(-float(raw_targets[i]) for i in range(7)))
    upper_common = min(A10D_MAX_DELAY_MS - float(raw_targets[i]) for i in range(7))
    if lower_common > upper_common + 1e-12:
        raise ValueError("microphone-derived absolute delays cannot fit the Awave A10D 0..15 ms range")
    targets = raw_targets + lower_common
    if np.any(targets < -1e-9) or np.any(targets > A10D_MAX_DELAY_MS + 1e-9):
        raise ArithmeticError("microphone-derived delay calculation produced an illegal A10D setting")
    return PhysicalDelaySolution(
        target_delays_ms=tuple(float(v) for v in np.clip(targets, 0.0, A10D_MAX_DELAY_MS)),
        relative_arrival_ms=tuple(float(v) for v in relative),
        geometry_residual_ms=None,
        common_offset_ms=float(lower_common),
        reference_emitter_index=reference_emitter_index,
        participating_emitter_indices=tuple(range(7)),
        sound_speed_m_s=None,
        geometry_tolerance_ms=None,
        arrival_uncertainty_ms=tuple(float(v) for v in relative_uncertainty),
        measurement_count=int(samples.shape[1]),
        method="microphone_arrival_median_with_repeatability_bound",
        source_dsp_state_fingerprint=source_dsp_state_fingerprint,
        microphone_position_assessment=microphone_position_assessment,
    )
