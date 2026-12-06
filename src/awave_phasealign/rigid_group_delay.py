"""Rigid-block delay search for the A10D front-stage/subwoofer integration.

The acoustic objective is the two front R6 emitters plus the single linked
subwoofer emitter. The CDT emitters are not added to that bass sum, but move
with the front block so the previously aligned front stage remains rigid.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .global_optimizer import (
    A10D_MAX_DELAY_MS,
    _log_frequency_quadrature_weights,
)


@dataclass(frozen=True)
class RigidGroupDelayResult:
    """One feasible relative-delay candidate expressed as DSP delay changes."""

    front_block_shift_ms: float
    subwoofer_shift_ms: float
    delay_shifts_ms: tuple[float, ...]
    target_delays_ms: tuple[float, ...]
    objective_score: float
    overlap_bin_count: int
    evaluated_candidates: int
    objective_emitter_indices: tuple[int, ...] = (2, 3, 6)
    front_block_emitter_indices: tuple[int, ...] = (0, 1, 2, 3)
    subwoofer_emitter_indices: tuple[int, ...] = (6,)
    phase_repeatability_was_supplied: bool = False
    source_dsp_state_fingerprint: str | None = None
    alignment_scope: str = "front_subwoofer_rigid"
    acoustic_crossover_fingerprint: str | None = None
    crossover_diagnostics: tuple = ()


def optimize_front_subwoofer_rigid_delay(
    frequency_hz: np.ndarray,
    responses: np.ndarray,
    *,
    active_masks: np.ndarray,
    current_delay_ms: np.ndarray,
    shift_candidates_ms: np.ndarray,
    phase_repeatability: np.ndarray | None = None,
) -> RigidGroupDelayResult:
    """Choose feasible shifts for the rigid front block and linked subwoofer.

    FRFs already include the current DSP state. A positive shift adds DSP
    delay; a negative shift removes part of the existing DSP delay. The
    acoustic objective contains only R6 L/R and the subwoofer. CDT L/R are
    shifted by exactly the same front-block amount but are not summed into
    this bass-region objective.

    Candidate shifts are supplied by the caller; no undocumented A10D delay
    increment is assumed. Every absolute target must remain in the physical
    0..15 ms range. When objective scores tie, the deterministic tie-breaker
    changes the fewest emitters, then the least total absolute delay, preferring
    the subwoofer-only move over a four-emitter front move.
    """
    f = np.asarray(frequency_hz, dtype=np.float64)
    h = np.asarray(responses, dtype=np.complex128)
    masks = np.asarray(active_masks)
    baseline = np.asarray(current_delay_ms, dtype=np.float64)
    raw_shifts = np.asarray(shift_candidates_ms)
    if f.ndim != 1 or len(f) < 3 or not np.all(np.isfinite(f)):
        raise ValueError("frequency_hz must be a finite 1D array with at least three bins")
    if np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0):
        raise ValueError("frequency_hz must be positive and strictly increasing")
    if h.shape != (7, len(f)):
        raise ValueError("responses must have shape [7, len(frequency_hz)]")
    if masks.shape != h.shape or masks.dtype != np.bool_:
        raise ValueError("active_masks must be a boolean array matching responses")
    if not np.all(np.isfinite(h[masks])):
        raise ValueError("active complex FRF bins must be finite")
    if baseline.shape != (7,) or not np.all(np.isfinite(baseline)):
        raise ValueError("current_delay_ms must contain seven finite physical-emitter delays")
    if np.any(baseline < 0.0) or np.any(baseline > A10D_MAX_DELAY_MS):
        raise ValueError("current A10D delays must lie within 0..15 ms")
    if raw_shifts.dtype.kind not in "iuf":
        raise ValueError("shift_candidates_ms must contain real numeric values")
    shifts = np.asarray(raw_shifts, dtype=np.float64)
    if (shifts.ndim != 1 or len(shifts) < 1 or not np.all(np.isfinite(shifts))
            or np.any(np.diff(shifts) <= 0.0)):
        raise ValueError("shift_candidates_ms must be finite and strictly increasing")
    if np.min(shifts) < -A10D_MAX_DELAY_MS or np.max(shifts) > A10D_MAX_DELAY_MS:
        raise ValueError("candidate shifts must lie within [-15, 15] ms")
    if not np.any(np.isclose(shifts, 0.0, atol=1e-12, rtol=0.0)):
        raise ValueError("shift_candidates_ms must include zero")

    objective = (2, 3, 6)
    front = (0, 1, 2, 3)
    subwoofer = (6,)
    objective_masks = masks[list(objective)]
    objective_h_input = h[list(objective)]
    active_objective_values = objective_h_input[objective_masks]
    if active_objective_values.size == 0:
        raise ValueError("objective group has no active measured response bins")
    objective_scale = float(np.max(np.abs(active_objective_values)))
    if not math.isfinite(objective_scale) or objective_scale <= 0.0:
        raise ValueError("objective overlap has no numerically usable measured amplitude")
    objective_h = np.zeros(objective_h_input.shape, dtype=np.complex128)
    np.divide(
        objective_h_input.real, objective_scale,
        out=objective_h.real, where=objective_masks,
    )
    np.divide(
        objective_h_input.imag, objective_scale,
        out=objective_h.imag, where=objective_masks,
    )
    objective_magnitudes = np.abs(objective_h)
    if phase_repeatability is None:
        repeatability = np.ones(h.shape, dtype=np.float64)
    else:
        raw_repeatability = np.asarray(phase_repeatability)
        if raw_repeatability.dtype.kind not in "iuf" or raw_repeatability.shape != h.shape:
            raise ValueError("phase_repeatability must be a real numeric array matching responses")
        active_repeatability = np.asarray(raw_repeatability[masks], dtype=np.float64)
        if (not np.all(np.isfinite(active_repeatability))
                or np.any((active_repeatability < 0.0) | (active_repeatability > 1.0))):
            raise ValueError("active phase_repeatability values must be finite and in [0, 1]")
        repeatability = np.zeros(h.shape, dtype=np.float64)
        repeatability[masks] = active_repeatability
    objective_repeatability = repeatability[list(objective)]
    # The bass-sum objective is evaluated only where both R6 channels and
    # the subwoofer are simultaneously valid and phase-repeatable.
    usable = np.all(
        objective_masks & (objective_magnitudes > 0.0) & (objective_repeatability > 0.0),
        axis=0,
    )
    if np.count_nonzero(usable) < 3:
        raise ValueError("R6 L/R and subwoofer must have at least three common usable overlap bins")
    weights = _log_frequency_quadrature_weights(f, usable)
    if not np.any(weights > 0.0):
        raise ValueError("objective overlap must span a contiguous frequency interval")
    selected_h = np.where(objective_masks[:, usable], objective_h[:, usable], 0.0j)
    selected_magnitudes = np.abs(selected_h)
    selected_repeatability = objective_repeatability[:, usable]
    magnitude_sum = np.sum(selected_magnitudes, axis=0)
    reliability = np.divide(
        np.sum(selected_repeatability * selected_magnitudes, axis=0),
        magnitude_sum,
        out=np.zeros_like(magnitude_sum),
        where=magnitude_sum > 0.0,
    )
    selected_weights = weights[usable] * reliability
    denominator = float(np.sum(
        selected_weights * np.square(magnitude_sum)
    ))
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("objective overlap has no usable measured energy")

    front_low = max(-float(baseline[index]) for index in front)
    front_high = min(A10D_MAX_DELAY_MS - float(baseline[index]) for index in front)
    sub_low = max(-float(baseline[index]) for index in subwoofer)
    sub_high = min(A10D_MAX_DELAY_MS - float(baseline[index]) for index in subwoofer)
    best = None
    evaluated = 0
    selected_f = f[usable]
    selected_weights = weights[usable]
    for front_shift in shifts:
        if front_shift < front_low - 1e-12 or front_shift > front_high + 1e-12:
            continue
        front_factor = np.exp(-2j * np.pi * selected_f * front_shift / 1000.0)
        for sub_shift in shifts:
            if sub_shift < sub_low - 1e-12 or sub_shift > sub_high + 1e-12:
                continue
            adjusted = selected_h.copy()
            adjusted[0] *= front_factor
            adjusted[1] *= front_factor
            adjusted[2] *= np.exp(-2j * np.pi * selected_f * sub_shift / 1000.0)
            summed = np.sum(adjusted, axis=0)
            score = float(
                np.sum(selected_weights * np.square(np.abs(summed))) / denominator
            )
            score = min(1.0, max(0.0, score))
            evaluated += 1
            changed_front = abs(float(front_shift)) > 1e-12
            changed_sub = abs(float(sub_shift)) > 1e-12
            changed_emitter_count = (len(front) if changed_front else 0) + (
                len(subwoofer) if changed_sub else 0
            )
            movement = (
                len(front) * abs(float(front_shift))
                + len(subwoofer) * abs(float(sub_shift))
            )
            tie_key = (
                int(changed_front) + int(changed_sub),
                changed_emitter_count,
                movement,
                int(changed_front),
                abs(float(front_shift)) + abs(float(sub_shift)),
            )
            candidate = (score, tie_key, float(front_shift), float(sub_shift))
            if (best is None or score > best[0] + 1e-12
                    or (abs(score - best[0]) <= 1e-12 and tie_key < best[1])):
                best = candidate

    if best is None:
        raise ValueError(
            "no candidate delay shifts fit the confirmed A10D 0..15 ms baseline"
        )
    _, _, front_shift, sub_shift = best
    shifts_by_emitter = [0.0] * 7
    for index in front:
        shifts_by_emitter[index] = front_shift
    for index in subwoofer:
        shifts_by_emitter[index] = sub_shift
    targets = tuple(
        float(baseline[index] + shifts_by_emitter[index]) for index in range(7)
    )
    if any(value < -1e-9 or value > A10D_MAX_DELAY_MS + 1e-9 for value in targets):
        raise ArithmeticError("rigid-group delay search produced an illegal A10D target")
    return RigidGroupDelayResult(
        front_block_shift_ms=front_shift,
        subwoofer_shift_ms=sub_shift,
        delay_shifts_ms=tuple(shifts_by_emitter),
        target_delays_ms=targets,
        objective_score=best[0],
        overlap_bin_count=int(np.count_nonzero(usable)),
        evaluated_candidates=evaluated,
        phase_repeatability_was_supplied=phase_repeatability is not None,
    )
