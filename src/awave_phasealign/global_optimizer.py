"""Seven-emitter A10D phase/time alignment candidate optimizer.

The solver uses an ideal frequency-independent Phase Rotation model. This is
an explicit provisional assumption, not a verified model of A10D firmware.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .acoustic_crossover import CrossoverTrendDiagnostic


A10D_EMITTER_CHANNEL_GROUPS = (
    (1,), (2,), (3,), (4,), (5,), (6,), (7, 8),
)
A10D_REFERENCE_EMITTER_INDEX = 1
A10D_MAX_DELAY_MS = 15.0
A10D_PHASE_STATES_DEG = np.arange(0, 360, 6, dtype=np.int16)
A10D_PHASE_STATES_DEG.setflags(write=False)


def _log_frequency_quadrature_weights(
    frequency_hz: np.ndarray, selected_mask: np.ndarray,
) -> np.ndarray:
    """Return trapezoidal integration weights over contiguous log-frequency runs.

    Invalid gaps are never bridged. A single isolated valid bin has no
    measurable bandwidth and therefore receives zero integration weight.
    The weights integrate per octave, avoiding a sampling-density bias when
    the same response is represented by a non-uniform frequency grid.
    """
    frequencies = np.asarray(frequency_hz, dtype=np.float64)
    selected = np.asarray(selected_mask, dtype=bool)
    if frequencies.ndim != 1 or selected.shape != frequencies.shape:
        raise ValueError("frequency grid and selected mask must be matching 1D arrays")
    weights = np.zeros(len(frequencies), dtype=np.float64)
    indices = np.flatnonzero(selected)
    if indices.size < 2:
        return weights
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    log_frequency = np.log2(frequencies)
    for run in runs:
        if len(run) < 2:
            continue
        x = log_frequency[run]
        run_weights = np.empty(len(run), dtype=np.float64)
        run_weights[0] = 0.5 * (x[1] - x[0])
        run_weights[-1] = 0.5 * (x[-1] - x[-2])
        if len(run) > 2:
            run_weights[1:-1] = 0.5 * (x[2:] - x[:-2])
        weights[run] = run_weights
    return weights


@dataclass(frozen=True)
class EmitterAlignment:
    channel_group: tuple[int, ...]
    overlap_bin_count: int
    reference_overlap_strength: float
    direct_reference_overlap_low_hz: float | None
    direct_reference_overlap_high_hz: float | None
    direct_reference_overlap_span_octaves: float | None
    is_reference: bool
    optimized: bool
    relative_delay_ms: float
    delay_ms: float
    phase_rotation_deg: int
    polarity_inverted: bool


@dataclass(frozen=True)
class SystemAlignmentResult:
    emitters: tuple[EmitterAlignment, ...]
    score: float
    iterations: int
    converged: bool
    evaluated_candidates: int
    overlap_bin_count: int
    common_delay_offset_ms: float
    reference_channel_group: tuple[int, ...]
    phase_model: str
    phase_model_verified: bool
    coherence_was_supplied: bool
    optimization_method: str
    acoustic_crossover_fingerprint: str | None = None
    crossover_diagnostics: tuple[CrossoverTrendDiagnostic, ...] = ()
    alignment_scope: str = "all_emitters"
    phase_repeatability_was_supplied: bool = False
    source_dsp_state_fingerprint: str | None = None
    source_measurement_context_fingerprint: str | None = None


def optimize_system_alignment(
    frequency_hz: np.ndarray,
    responses: np.ndarray,
    *,
    active_masks: np.ndarray,
    delay_candidates_ms: np.ndarray,
    current_delay_ms: np.ndarray | None = None,
    coherence: np.ndarray | None = None,
    phase_repeatability: np.ndarray | None = None,
    allow_polarity_inversion: bool = True,
    max_iterations: int = 20,
    convergence_tolerance: float = 1e-10,
    alignment_scope: str = "all_emitters",
    adjustable_groups: tuple[tuple[int, ...], ...] | None = None,
) -> SystemAlignmentResult:
    """Optimize the selected emitter scope; default low-level scope includes all emitters.

    responses and active_masks have shape [7, frequency_bins], in the physical
    A10D order: outputs 1, 2, 3, 4, 5, 6, then linked 7-8.
    Here active_masks mean measurement-validity masks only. They must not be
    interpreted as crossover/passband definitions. REW crossover/EQ settings
    remain fixed outside this optimizer.

    Delay candidates are relative corrections to the measured current DSP
    state. The right CDT ES-02A remains the REW timing-reference identity, but its DSP controls are optimized like any other included emitter. The optional
    current_delay_ms is the seven-emitter absolute DSP baseline in physical
    order; omitted values mean a zero-delay baseline for legacy callers. The
    optimizer applies corrections to that baseline, then applies the smallest
    common offset (positive or negative) needed to fit all absolute settings
    into [0, 15] ms. A common offset preserves every inter-emitter delay.

    Each emitter also receives a continuous reference_overlap_strength: the
    strongest bottleneck path of pairwise spectral-overlap strengths to the
    right-CDT reference. Pair strength is the ratio of log-frequency integrals
    2*integral(|Ha||Hb| d(log2 f)) / integral((|Ha|^2+|Hb|^2) d(log2 f))
    over contiguous common valid bands. This bounded diagnostic exposes weak-tail-only
    connections without imposing an arbitrary frequency cutoff or claiming a
    calibrated confidence probability. Each graph edge requires at least
    three common bins with positive integrated bandwidth in contiguous valid
    runs.

    The objective is measured-magnitude-weighted phase-summation efficiency over
    bins where at least two measured emitters overlap, integrated per octave
    with trapezoidal weights on contiguous valid runs. Measured coherence and
    repeatability-derived phase consistency are separate optional reliability
    weights; phase consistency is not classical coherence and no coherence is fabricated:
        |sum(H_i)|^2 / (sum(|H_i|))^2
    It does not optimize tonal balance, EQ, crossover shape, or loudness.
    Phase Rotation is provisionally modeled as a constant phase offset across
    frequency. Coordinate descent runs in forward and reverse emitter order
    and returns the better local candidate, not a proven global optimum. If
    both optional weights are omitted, accepted bins receive uniform
    reliability weighting.
    """
    f = np.asarray(frequency_hz, dtype=np.float64)
    h_input = np.asarray(responses, dtype=np.complex128)
    masks_input = np.asarray(active_masks)
    if f.ndim != 1 or len(f) < 3 or not np.all(np.isfinite(f)):
        raise ValueError("frequency_hz must be a finite 1D array with at least three bins")
    if np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError("frequency_hz must be positive and strictly increasing")
    if h_input.shape != (7, len(f)):
        raise ValueError("responses must have shape [7, len(frequency_hz)]")
    if masks_input.shape != h_input.shape or masks_input.dtype != np.bool_:
        raise ValueError("active_masks must be a boolean array with the same shape as responses")
    if not np.all(np.isfinite(h_input[masks_input])):
        raise ValueError("active complex FRF bins must be finite")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not isinstance(allow_polarity_inversion, bool):
        raise ValueError("allow_polarity_inversion must be bool")
    if alignment_scope not in {"all_emitters", "front_stage", "front_midbass"}:
        raise ValueError("alignment_scope must be all_emitters, front_stage or front_midbass")
    if (isinstance(convergence_tolerance, bool)
            or not isinstance(convergence_tolerance, (int, float))
            or not math.isfinite(float(convergence_tolerance))
            or convergence_tolerance < 0):
        raise ValueError("convergence_tolerance must be a finite non-negative real number")

    raw_delays = np.asarray(delay_candidates_ms)
    if raw_delays.dtype.kind not in "iuf":
        raise ValueError("delay_candidates_ms must contain real numeric values")
    delays = np.asarray(raw_delays, dtype=np.float64)
    if (delays.ndim != 1 or len(delays) < 1 or not np.all(np.isfinite(delays))
            or np.any(np.diff(delays) <= 0)):
        raise ValueError("delay_candidates_ms must be a finite strictly increasing 1D grid")
    if np.min(delays) < -A10D_MAX_DELAY_MS or np.max(delays) > A10D_MAX_DELAY_MS:
        raise ValueError("relative delay candidates must lie within [-15, 15] ms")
    if not np.any(np.isclose(delays, 0.0, atol=1e-12, rtol=0.0)):
        raise ValueError("delay_candidates_ms must include 0 ms")

    if current_delay_ms is None:
        baseline_delays = np.zeros(7, dtype=np.float64)
    else:
        raw_baseline = np.asarray(current_delay_ms)
        if raw_baseline.dtype.kind not in "iuf":
            raise ValueError("current_delay_ms must contain real numeric values")
        baseline_delays = np.asarray(raw_baseline, dtype=np.float64)
        if (baseline_delays.shape != (7,)
                or not np.all(np.isfinite(baseline_delays))
                or np.any(baseline_delays < 0.0)
                or np.any(baseline_delays > A10D_MAX_DELAY_MS)):
            raise ValueError("current_delay_ms must contain seven finite A10D values in [0, 15] ms")

    if coherence is None:
        coh_input = np.ones(h_input.shape, dtype=np.float64)
    else:
        raw_coherence = np.asarray(coherence)
        if raw_coherence.dtype.kind not in "iuf":
            raise ValueError("coherence must contain real numeric values")
        if raw_coherence.shape != h_input.shape:
            raise ValueError("coherence must have the same shape as responses")
        active_coherence = np.asarray(raw_coherence[masks_input], dtype=np.float64)
        if (not np.all(np.isfinite(active_coherence))
                or np.any((active_coherence < 0) | (active_coherence > 1))):
            raise ValueError("active coherence values must be finite and in [0, 1]")
        coh_input = np.zeros(h_input.shape, dtype=np.float64)
        coh_input[masks_input] = active_coherence

    if phase_repeatability is None:
        phase_repeatability_input = np.ones(h_input.shape, dtype=np.float64)
    else:
        raw_repeatability = np.asarray(phase_repeatability)
        if raw_repeatability.dtype.kind not in "iuf":
            raise ValueError("phase_repeatability must contain real numeric values")
        if raw_repeatability.shape != h_input.shape:
            raise ValueError("phase_repeatability must have the same shape as responses")
        active_repeatability = np.asarray(raw_repeatability[masks_input], dtype=np.float64)
        if (not np.all(np.isfinite(active_repeatability))
                or np.any((active_repeatability < 0) | (active_repeatability > 1))):
            raise ValueError("active phase_repeatability values must be finite and in [0, 1]")
        phase_repeatability_input = np.zeros(h_input.shape, dtype=np.float64)
        phase_repeatability_input[masks_input] = active_repeatability

    included_emitters = np.ones(7, dtype=bool)
    if alignment_scope == "front_stage":
        included_emitters[[4, 5]] = False
    elif alignment_scope == "front_midbass":
        included_emitters[[4, 5, 6]] = False
    objective_masks = masks_input & included_emitters[:, None]
    if adjustable_groups is None:
        optimization_groups = tuple((index,) for index in range(7) if included_emitters[index])
    else:
        if not isinstance(adjustable_groups, tuple) or not adjustable_groups:
            raise ValueError("adjustable_groups must be a non-empty tuple of emitter-index groups")
        flattened_groups = []
        for group in adjustable_groups:
            if not isinstance(group, tuple) or not group:
                raise ValueError("each adjustable group must be a non-empty tuple")
            if any(type(index) is not int or not 0 <= index < 7 for index in group):
                raise ValueError("adjustable group indices must be integers from 0 through 6")
            if len(set(group)) != len(group):
                raise ValueError("emitter indices within an adjustable group must be unique")
            if any(not included_emitters[index] for index in group):
                raise ValueError("adjustable groups cannot include emitters excluded by alignment_scope")
            flattened_groups.extend(group)
        expected = [index for index in range(7) if included_emitters[index]]
        if sorted(flattened_groups) != expected:
            raise ValueError("adjustable groups must partition every included emitter exactly once")
        optimization_groups = adjustable_groups
    # Coherence is a relative reliability weight. Multiplying every supplied
    # coherence value by the same positive constant must not change the
    # objective, so normalize before weighted sums to preserve subnormal
    # measurements (for example, coherence values around 1e-320).
    if coherence is not None:
        objective_coherence = coh_input[objective_masks]
        coherence_scale = (
            float(np.max(objective_coherence))
            if objective_coherence.size else 0.0
        )
        if coherence_scale > 0.0:
            coh_input = coh_input / coherence_scale
    if phase_repeatability is not None:
        objective_repeatability = phase_repeatability_input[objective_masks]
        repeatability_scale = (
            float(np.max(objective_repeatability))
            if objective_repeatability.size else 0.0
        )
        if repeatability_scale > 0.0:
            phase_repeatability_input = phase_repeatability_input / repeatability_scale
    input_magnitudes = np.abs(h_input)
    # Subnormal but non-zero FRF amplitudes remain usable: the common
    # scale normalization below brings them into a safe numerical range.
    active_response = objective_masks & (input_magnitudes > 0.0)
    active_response &= coh_input > 0
    active_response &= phase_repeatability_input > 0
    # The objective is invariant to a common FRF gain scale. Normalize before
    # summation/squaring so very large or very small but finite measurement
    # units cannot overflow or underflow the objective weights.
    if not np.any(active_response):
        raise ValueError("no non-zero active emitter responses")
    response_scale = float(np.max(input_magnitudes[active_response]))
    if not math.isfinite(response_scale) or response_scale <= 0.0:
        raise ValueError("active emitter responses have no numerically usable amplitude")
    # Divide real and imaginary components separately. Complex scalar
    # division can overflow internally for subnormal denominators even when
    # each normalized component is mathematically bounded by one.
    h = np.zeros(h_input.shape, dtype=np.complex128)
    np.divide(
        h_input.real, response_scale, out=h.real, where=active_response,
    )
    np.divide(
        h_input.imag, response_scale, out=h.imag, where=active_response,
    )
    magnitudes = np.abs(h)
    sum_magnitudes = np.sum(magnitudes, axis=0)
    active_count = np.sum(active_response, axis=0)
    reliability = np.divide(
        np.sum(coh_input * phase_repeatability_input * magnitudes, axis=0),
        sum_magnitudes,
        out=np.zeros_like(sum_magnitudes),
        where=sum_magnitudes > 0,
    )
    usable = (
        (active_count >= 2)
        & (sum_magnitudes > 0.0)
        & (reliability > 0)
    )
    if np.count_nonzero(usable) < 3:
        raise ValueError("fewer than three usable frequency bins with emitter overlap")
    frequency_weights = _log_frequency_quadrature_weights(f, usable)
    if not np.any(frequency_weights > 0.0):
        raise ValueError("usable frequency bins do not cover a contiguous frequency interval")
    reference_overlap = usable & active_response[A10D_REFERENCE_EMITTER_INDEX]
    if np.count_nonzero(reference_overlap) < 3:
        raise ValueError("right CDT reference must overlap at least three usable bins")
    emitter_overlap_counts = np.count_nonzero(active_response[:, usable], axis=1)
    insufficient = [
        index for index, count in enumerate(emitter_overlap_counts)
        if index != A10D_REFERENCE_EMITTER_INDEX and 0 < count < 3
    ]
    if insufficient:
        raise ValueError("each emitter included in an overlap must have at least three usable bins")
    pair_overlap = np.zeros((7, 7), dtype=np.int64)
    pair_contiguous_overlap = np.zeros((7, 7), dtype=np.int64)
    pair_strength = np.zeros((7, 7), dtype=np.float64)
    for left in range(7):
        for right in range(left + 1, 7):
            common = usable & active_response[left] & active_response[right]
            count = int(np.count_nonzero(common))
            pair_overlap[left, right] = count
            pair_overlap[right, left] = count
            if count:
                left_mag = magnitudes[left, common]
                right_mag = magnitudes[right, common]
                full_overlap_weights = _log_frequency_quadrature_weights(f, common)
                overlap_weights = full_overlap_weights[common]
                contiguous_count = int(np.count_nonzero(overlap_weights > 0.0))
                pair_contiguous_overlap[left, right] = contiguous_count
                pair_contiguous_overlap[right, left] = contiguous_count
                # Bounded, level-sensitive spectral overlap integrated per
                # octave. Disconnected valid runs are integrated separately;
                # invalid gaps cannot inflate the apparent overlap bandwidth.
                scale = float(max(np.max(left_mag), np.max(right_mag)))
                if scale > 0.0 and math.isfinite(scale) and np.sum(overlap_weights) > 0.0:
                    left_scaled = left_mag / scale
                    right_scaled = right_mag / scale
                    denominator = float(
                        np.dot(overlap_weights, np.square(left_scaled))
                        + np.dot(overlap_weights, np.square(right_scaled))
                    )
                    if denominator > 0.0:
                        strength = float(
                            2.0 * np.dot(overlap_weights, left_scaled * right_scaled)
                            / denominator
                        )
                        pair_strength[left, right] = strength
                        pair_strength[right, left] = strength
    # Keep connectivity as a topological/validity check, but require positive
    # integrated bandwidth on every edge; three isolated bins do not form a
    # continuous overlap. Also calculate the strongest bottleneck path from
    # the fixed reference. The latter is
    # continuous diagnostic evidence, not a probability or a pass threshold.
    connected = {A10D_REFERENCE_EMITTER_INDEX}
    pending = [A10D_REFERENCE_EMITTER_INDEX]
    while pending:
        current = pending.pop()
        for neighbor in range(7):
            if (pair_contiguous_overlap[current, neighbor] >= 3
                    and pair_strength[current, neighbor] > 0.0
                    and neighbor not in connected):
                connected.add(neighbor)
                pending.append(neighbor)

    # Widest-path relaxation propagates improved bottleneck strengths even
    # when a better route is discovered after a node was first visited.
    reference_strength = np.zeros(7, dtype=np.float64)
    reference_strength[A10D_REFERENCE_EMITTER_INDEX] = 1.0
    for _ in range(7):
        changed_strength = False
        for left in range(7):
            if reference_strength[left] <= 0.0:
                continue
            for right in range(7):
                if (pair_contiguous_overlap[left, right] < 3
                        or pair_strength[left, right] <= 0.0):
                    continue
                candidate = min(
                    reference_strength[left], pair_strength[left, right]
                )
                if candidate > reference_strength[right]:
                    reference_strength[right] = candidate
                    changed_strength = True
        if not changed_strength:
            break
    disconnected = [
        index for index, count in enumerate(emitter_overlap_counts)
        if count > 0 and index not in connected
    ]
    if disconnected:
        raise ValueError(
            "every emitter with overlap data must be connected to the right CDT reference "
            "through at least three common usable bins per link"
        )

    # Report the actual frequency extent of each emitter's direct overlap
    # with the REW timing-reference measurement. This is diagnostic only: a three-bin edge can
    # be topologically connected while covering a very narrow band.
    direct_reference_ranges = []
    for emitter_index in range(7):
        common = (
            usable
            & active_response[emitter_index]
            & active_response[A10D_REFERENCE_EMITTER_INDEX]
        )
        if np.any(common):
            overlap_frequencies = f[common]
            low_hz = float(overlap_frequencies[0])
            high_hz = float(overlap_frequencies[-1])
            span_octaves = (
                float(np.log2(high_hz / low_hz))
                if high_hz > low_hz else 0.0
            )
            direct_reference_ranges.append((low_hz, high_hz, span_octaves))
        else:
            direct_reference_ranges.append((None, None, None))

    f = f[usable]
    h = h[:, usable]
    magnitudes = magnitudes[:, usable]
    reliability = reliability[usable]
    denominator = np.square(np.sum(magnitudes, axis=0))
    objective_weights = frequency_weights[usable] * reliability
    total_weight = float(np.sum(denominator * objective_weights))
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("usable overlap bins have zero total weight")

    delay_values = delays
    phase_values = A10D_PHASE_STATES_DEG.astype(np.float64)
    phase_factors = np.exp(1j * np.deg2rad(phase_values))

    def current_score(sum_response: np.ndarray) -> float:
        score = float(
            np.sum(objective_weights * np.square(np.abs(sum_response)))
            / total_weight
        )
        return min(1.0, max(0.0, score))

    def run_coordinate_descent(group_order):
        relative_delays = np.zeros(7, dtype=np.float64)
        net_phases = np.zeros(7, dtype=np.int16)
        contributions = h.copy()
        total_sum = np.sum(contributions, axis=0)
        score = current_score(total_sum)
        evaluated = 0
        converged = False
        iterations = 0

        for iteration in range(1, max_iterations + 1):
            changed = False
            for group_index in group_order:
                group = optimization_groups[group_index]
                group_indices = np.asarray(group, dtype=np.int64)
                if not np.any(emitter_overlap_counts[group_indices] > 0):
                    continue
                base = total_sum - np.sum(contributions[group_indices], axis=0)
                best_score = score
                best_delay = float(relative_delays[group[0]])
                best_phase = int(net_phases[group[0]])
                best_components = contributions[group_indices].copy()
                best_group_contribution = np.sum(best_components, axis=0)

                for candidate_delay in delay_values:
                    proposed = relative_delays.copy()
                    proposed[group_indices] = float(candidate_delay)
                    proposed_absolute = baseline_delays[included_emitters] + proposed[included_emitters]
                    if float(np.ptp(proposed_absolute)) > A10D_MAX_DELAY_MS + 1e-12:
                        continue
                    delayed_components = h[group_indices] * np.exp(
                        -2j * np.pi * f[None, :] * (candidate_delay / 1000.0)
                    )
                    delayed_group = np.sum(delayed_components, axis=0)
                    cross_term = np.sum(objective_weights * np.conj(base) * delayed_group)
                    constant_term = float(np.sum(
                        objective_weights * (
                            np.square(np.abs(base)) + np.square(np.abs(delayed_group))
                        )
                    ))
                    candidate_scores = (
                        constant_term + 2.0 * np.real(cross_term * phase_factors)
                    ) / total_weight
                    evaluated += len(phase_values)
                    phase_index = int(np.argmax(candidate_scores))
                    candidate_score = float(candidate_scores[phase_index])
                    if candidate_score > best_score + convergence_tolerance:
                        best_score = candidate_score
                        best_delay = float(candidate_delay)
                        best_phase = int(phase_values[phase_index])
                        best_components = delayed_components * phase_factors[phase_index]
                        best_group_contribution = np.sum(best_components, axis=0)

                if best_score > score + convergence_tolerance:
                    relative_delays[group_indices] = best_delay
                    net_phases[group_indices] = best_phase
                    contributions[group_indices] = best_components
                    total_sum = base + best_group_contribution
                    score = best_score
                    changed = True
            iterations = iteration
            if not changed:
                converged = True
                break

        return {
            "relative_delays": relative_delays,
            "net_phases": net_phases,
            "total_sum": total_sum,
            "score": score,
            "evaluated": evaluated,
            "converged": converged,
            "iterations": iterations,
        }

    # Coordinate descent can settle in different local maxima depending on
    # emitter update order. Run both deterministic orderings and retain the
    # better candidate; this reduces order sensitivity without claiming a
    # globally optimal solution.
    forward = run_coordinate_descent(range(len(optimization_groups)))
    reverse = run_coordinate_descent(tuple(reversed(range(len(optimization_groups)))))
    best_run = reverse if reverse["score"] > forward["score"] else forward
    relative_delays = best_run["relative_delays"]
    net_phases = best_run["net_phases"]
    total_sum = best_run["total_sum"]
    converged = best_run["converged"]
    iterations = best_run["iterations"]
    evaluated = forward["evaluated"] + reverse["evaluated"]

    # Compute the common offset only across emitters included in this stage.
    # Excluded channels retain their confirmed absolute settings unchanged.
    unshifted_delays = baseline_delays + relative_delays
    selected_delays = unshifted_delays[included_emitters]
    lower_offset = -float(np.min(selected_delays))
    upper_offset = A10D_MAX_DELAY_MS - float(np.max(selected_delays))
    if lower_offset > upper_offset + 1e-10:
        raise ArithmeticError("optimized delay spread cannot be represented by A10D 0–15 ms controls")
    common_offset = min(max(0.0, lower_offset), upper_offset)
    actual_delays = baseline_delays.copy()
    actual_delays[included_emitters] = selected_delays + common_offset
    if (np.min(actual_delays[included_emitters]) < -1e-10
            or np.max(actual_delays[included_emitters]) > A10D_MAX_DELAY_MS + 1e-10):
        raise ArithmeticError("optimized delay set cannot be represented by A10D 0–15 ms controls")

    group_optimized = np.zeros(7, dtype=np.bool_)
    for group in optimization_groups:
        indices = np.asarray(group, dtype=np.int64)
        group_has_candidate = bool(np.any(emitter_overlap_counts[indices] >= 3))
        group_optimized[indices] = group_has_candidate

    settings = []
    for index, channel_group in enumerate(A10D_EMITTER_CHANNEL_GROUPS):
        net_phase = int(net_phases[index])
        if allow_polarity_inversion and net_phase >= 180:
            polarity = True
            phase_rotation = net_phase - 180
        else:
            polarity = False
            phase_rotation = net_phase
        overlap_count = int(emitter_overlap_counts[index])
        settings.append(EmitterAlignment(
            channel_group=channel_group,
            overlap_bin_count=overlap_count,
            reference_overlap_strength=float(reference_strength[index]),
            direct_reference_overlap_low_hz=direct_reference_ranges[index][0],
            direct_reference_overlap_high_hz=direct_reference_ranges[index][1],
            direct_reference_overlap_span_octaves=direct_reference_ranges[index][2],
            is_reference=(index == A10D_REFERENCE_EMITTER_INDEX),
            optimized=bool(group_optimized[index]),
            relative_delay_ms=float(relative_delays[index]),
            delay_ms=float(actual_delays[index]),
            phase_rotation_deg=phase_rotation,
            polarity_inverted=polarity,
        ))

    return SystemAlignmentResult(
        emitters=tuple(settings),
        score=current_score(total_sum),
        iterations=iterations,
        converged=converged,
        evaluated_candidates=evaluated,
        overlap_bin_count=int(np.count_nonzero(usable)),
        common_delay_offset_ms=float(common_offset),
        reference_channel_group=A10D_EMITTER_CHANNEL_GROUPS[A10D_REFERENCE_EMITTER_INDEX],
        phase_model="ideal_frequency_independent_constant_phase",
        phase_model_verified=False,
        coherence_was_supplied=coherence is not None,
        optimization_method="bidirectional_coordinate_descent_local_candidate",
        alignment_scope=alignment_scope,
        phase_repeatability_was_supplied=phase_repeatability is not None,
    )
