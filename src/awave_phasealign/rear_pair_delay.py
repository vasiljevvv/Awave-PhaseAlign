"""Isolated rear Tonemix stereo-pair delay optimization.

The pair is optimized only against its own measured acoustic sum. The right
CDT remains the timing-marker path in capture, but is deliberately not an
acoustic objective emitter because its passband need not overlap the rear
midbass. All recommendations are differential to a confirmed DSP baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .global_optimizer import A10D_MAX_DELAY_MS, _log_frequency_quadrature_weights


@dataclass(frozen=True)
class RearPairDelayResult:
    delay_shifts_ms: tuple[float, ...]
    target_delays_ms: tuple[float, ...]
    objective_score: float
    overlap_bin_count: int
    evaluated_candidates: int
    objective_emitter_indices: tuple[int, ...] = (4, 5)
    phase_repeatability_was_supplied: bool = False
    source_dsp_state_fingerprint: str | None = None
    alignment_scope: str = "rear_pair_isolated"
    acoustic_crossover_fingerprint: str | None = None
    crossover_diagnostics: tuple = ()


def optimize_rear_pair_delay(
    frequency_hz: np.ndarray,
    responses: np.ndarray,
    *,
    active_masks: np.ndarray,
    current_delay_ms: np.ndarray,
    shift_candidates_ms: np.ndarray,
    phase_repeatability: np.ndarray | None = None,
) -> RearPairDelayResult:
    """Find rear L/R differential delay corrections without touching front/sub.

    FRFs already include the confirmed current DSP state. The right CDT is
    retained as the external timing marker in measurement acquisition, not
    included in the rear-pair acoustic sum. No phase-rotation model is assumed.
    """
    f = np.asarray(frequency_hz, dtype=np.float64)
    h = np.asarray(responses, dtype=np.complex128)
    masks = np.asarray(active_masks)
    baseline = np.asarray(current_delay_ms, dtype=np.float64)
    raw_shifts = np.asarray(shift_candidates_ms)
    if f.ndim != 1 or len(f) < 3 or not np.all(np.isfinite(f)) or np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError("frequency_hz must be finite, positive and strictly increasing")
    if h.shape != (7, len(f)):
        raise ValueError("responses must have shape [7, len(frequency_hz)]")
    if masks.shape != h.shape or masks.dtype != np.bool_:
        raise ValueError("active_masks must be a boolean array matching responses")
    if not np.all(np.isfinite(h[masks])):
        raise ValueError("active complex FRF bins must be finite")
    if baseline.shape != (7,) or not np.all(np.isfinite(baseline)) or np.any(baseline < 0) or np.any(baseline > A10D_MAX_DELAY_MS):
        raise ValueError("current A10D delays must contain seven values within 0..15 ms")
    if raw_shifts.dtype.kind not in "iuf":
        raise ValueError("shift_candidates_ms must contain real numeric values")
    shifts = np.asarray(raw_shifts, dtype=np.float64)
    if shifts.ndim != 1 or len(shifts) < 1 or not np.all(np.isfinite(shifts)) or np.any(np.diff(shifts) <= 0):
        raise ValueError("shift_candidates_ms must be finite and strictly increasing")
    if np.min(shifts) < -15.0 or np.max(shifts) > 15.0 or not np.any(np.isclose(shifts, 0.0, atol=1e-12, rtol=0.0)):
        raise ValueError("candidate shifts must lie within [-15, 15] ms and include zero")

    pair = (4, 5)
    pair_h = h[list(pair)]
    pair_masks = masks[list(pair)]
    if phase_repeatability is None:
        pair_repeatability = np.ones(pair_h.shape, dtype=np.float64)
    else:
        raw = np.asarray(phase_repeatability)
        if raw.shape != h.shape or raw.dtype.kind not in "iuf":
            raise ValueError("phase_repeatability must be a real numeric array matching responses")
        pair_repeatability = np.asarray(raw[list(pair)], dtype=np.float64)
        selected = pair_repeatability[pair_masks]
        if not np.all(np.isfinite(selected)) or np.any(selected < 0) or np.any(selected > 1):
            raise ValueError("active phase_repeatability values must be finite and in [0, 1]")
    magnitudes = np.abs(pair_h)
    usable = np.all(pair_masks & (magnitudes > 0) & (pair_repeatability > 0), axis=0)
    if np.count_nonzero(usable) < 3:
        raise ValueError("rear Tonemix L/R must have at least three common repeatable overlap bins")
    weights = _log_frequency_quadrature_weights(f, usable)
    if not np.any(weights > 0):
        raise ValueError("rear-pair overlap must span a contiguous frequency interval")
    selected_h = pair_h[:, usable]
    selected_mag = np.abs(selected_h)
    reliability = np.min(pair_repeatability[:, usable], axis=0)
    selected_weights = weights[usable] * reliability
    denominator = float(np.sum(selected_weights * np.square(np.sum(selected_mag, axis=0))))
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("rear-pair overlap has no usable measured energy")

    lows = [-float(baseline[index]) for index in pair]
    highs = [A10D_MAX_DELAY_MS - float(baseline[index]) for index in pair]
    best = None
    evaluated = 0
    selected_f = f[usable]
    for left_shift in shifts:
        if left_shift < lows[0] - 1e-12 or left_shift > highs[0] + 1e-12:
            continue
        left_factor = np.exp(-2j * np.pi * selected_f * left_shift / 1000.0)
        for right_shift in shifts:
            if right_shift < lows[1] - 1e-12 or right_shift > highs[1] + 1e-12:
                continue
            adjusted = selected_h.copy()
            adjusted[0] *= left_factor
            adjusted[1] *= np.exp(-2j * np.pi * selected_f * right_shift / 1000.0)
            score = float(np.sum(selected_weights * np.square(np.abs(np.sum(adjusted, axis=0)))) / denominator)
            score = min(1.0, max(0.0, score))
            evaluated += 1
            changed = int(abs(float(left_shift)) > 1e-12) + int(abs(float(right_shift)) > 1e-12)
            # Preserve the rear pair's mean arrival time relative to the front-stage marker.
            # When several differential corrections yield the same acoustic sum,
            # prefer a zero-mean pair shift before minimizing the number/magnitude
            # of changed channels.
            tie = (
                abs(float(left_shift) + float(right_shift)),
                changed,
                abs(float(left_shift)) + abs(float(right_shift)),
                abs(float(left_shift)),
                abs(float(right_shift)),
            )
            candidate = (score, tie, float(left_shift), float(right_shift))
            if best is None or score > best[0] + 1e-12 or (abs(score - best[0]) <= 1e-12 and tie < best[1]):
                best = candidate
    if best is None:
        raise ValueError("no rear-pair delay candidates fit the confirmed A10D 0..15 ms baseline")
    _, _, left_shift, right_shift = best
    shifts_by_emitter = [0.0] * 7
    shifts_by_emitter[4], shifts_by_emitter[5] = left_shift, right_shift
    targets = tuple(float(baseline[i] + shifts_by_emitter[i]) for i in range(7))
    return RearPairDelayResult(
        delay_shifts_ms=tuple(shifts_by_emitter),
        target_delays_ms=targets,
        objective_score=best[0],
        overlap_bin_count=int(np.count_nonzero(usable)),
        evaluated_candidates=evaluated,
        phase_repeatability_was_supplied=phase_repeatability is not None,
    )
