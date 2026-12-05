"""Complex-domain validation of measured multi-emitter acoustic summation.

This module compares a simultaneous group measurement with the complex sum of
individual FRFs captured at the same microphone position, reference path,
playback level and unchanged DSP state. It is diagnostic only: it never changes
alignment settings, optimizer weights, or the REW crossover/EQ baseline.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np


# Indices follow A10D physical emitter order:
# 0 CDT-L, 1 CDT-R, 2 R6-L, 3 R6-R, 4 Tonemix-L, 5 Tonemix-R, 6 sub.
A10D_SUMMATION_GROUPS = (
    ("cdt_stereo", (0, 1)),
    ("front_midbass_stereo", (2, 3)),
    ("rear_midbass_stereo", (4, 5)),
    ("subwoofer_plus_front_midbass", (2, 3, 6)),
    ("front_midbass_plus_cdt", (0, 1, 2, 3)),
)


@dataclass(frozen=True)
class ComplexSummationDiagnostic:
    """Measured-vs-predicted complex summation metrics for one emitter group."""

    emitter_indices: tuple[int, ...]
    frequency_bin_count: int
    frequency_min_hz: float | None
    frequency_max_hz: float | None
    weighted_rms_complex_residual_fraction: float | None
    weighted_median_magnitude_error_db: float | None
    weighted_median_phase_error_deg: float | None
    weighted_median_predicted_cancellation_ratio: float | None
    weighted_median_measured_cancellation_ratio: float | None
    weighted_median_overlap_balance: float | None
    status: str


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    usable = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(usable):
        return None
    selected_values = values[usable]
    selected_weights = weights[usable]
    order = np.argsort(selected_values, kind="stable")
    selected_values = selected_values[order]
    selected_weights = selected_weights[order]
    midpoint = 0.5 * float(np.sum(selected_weights))
    index = int(np.searchsorted(np.cumsum(selected_weights), midpoint, side="left"))
    return float(selected_values[min(index, len(selected_values) - 1)])


def diagnose_complex_summation(
    frequency_hz: np.ndarray,
    individual_responses: np.ndarray,
    individual_valid_masks: np.ndarray,
    measured_combined_response: np.ndarray,
    measured_combined_valid_mask: np.ndarray,
    *,
    emitter_indices: Sequence[int],
) -> ComplexSummationDiagnostic:
    """Compare a simultaneous group capture against its predicted complex sum.

    The caller must supply individual FRFs measured after the same manual DSP
    corrections used during the combined capture. All captures must share the
    same mic position, acoustic reference path, frequency grid, playback level,
    and unchanged routing/DSP state.

    Only bins valid in every selected individual FRF and in the combined
    capture are considered. Bins are weighted by measured contribution balance:
    equal contributors receive full weight; bins dominated by one emitter
    approach zero weight. This is derived from the measured FRFs, not from
    nominal crossover frequencies. No pass/fail threshold is imposed.

    A high residual can indicate non-linear behavior, changed routing/level,
    measurement instability, or a mismatch in reference/time alignment. The
    diagnostic alone cannot identify the cause.
    """
    f = np.asarray(frequency_hz, dtype=np.float64)
    responses = np.asarray(individual_responses, dtype=np.complex128)
    masks = np.asarray(individual_valid_masks)
    combined = np.asarray(measured_combined_response, dtype=np.complex128)
    combined_mask = np.asarray(measured_combined_valid_mask)

    if f.ndim != 1 or len(f) < 3 or not np.all(np.isfinite(f)):
        raise ValueError("frequency_hz must be finite 1D with at least three bins")
    if np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0):
        raise ValueError("frequency_hz must be positive and strictly increasing")
    if responses.shape != (7, len(f)):
        raise ValueError("individual_responses must have shape [7, len(frequency_hz)]")
    if masks.shape != responses.shape or masks.dtype != np.bool_:
        raise ValueError("individual_valid_masks must be boolean and match individual_responses")
    if combined.shape != f.shape:
        raise ValueError("measured_combined_response must match frequency_hz")
    if combined_mask.shape != f.shape or combined_mask.dtype != np.bool_:
        raise ValueError("measured_combined_valid_mask must be boolean and match frequency_hz")
    if not isinstance(emitter_indices, Sequence) or isinstance(emitter_indices, (str, bytes)):
        raise TypeError("emitter_indices must be a sequence of physical emitter indices")
    indices = tuple(emitter_indices)
    if (len(indices) < 2 or any(type(index) is not int or not 0 <= index < 7 for index in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("emitter_indices must contain at least two unique indices from 0 through 6")

    selected = responses[np.asarray(indices, dtype=np.intp)]
    selected_masks = masks[np.asarray(indices, dtype=np.intp)]
    common = combined_mask & np.all(selected_masks, axis=0)
    finite_individual = np.all(
        np.isfinite(selected.real) & np.isfinite(selected.imag), axis=0,
    )
    finite_combined = np.isfinite(combined.real) & np.isfinite(combined.imag)
    common &= finite_individual & finite_combined

    if not np.any(common):
        return ComplexSummationDiagnostic(
            indices, 0, None, None, None, None, None, None, None, None,
            "insufficient_common_valid_data",
        )

    selected = selected[:, common]
    measured = combined[common]
    frequencies = f[common]
    magnitudes = np.abs(selected)
    magnitude_sum = np.sum(magnitudes, axis=0)
    numerical_floor = np.finfo(np.float64).tiny
    nonzero = magnitude_sum > numerical_floor
    if not np.any(nonzero):
        return ComplexSummationDiagnostic(
            indices, 0, None, None, None, None, None, None, None, None,
            "insufficient_common_overlap_data",
        )

    selected = selected[:, nonzero]
    measured = measured[nonzero]
    frequencies = frequencies[nonzero]
    magnitudes = magnitudes[:, nonzero]
    magnitude_sum = magnitude_sum[nonzero]
    predicted = np.sum(selected, axis=0)

    # Normalize contribution balance to [0, 1] for any group size >= 2.
    # This is a descriptive weighting of actual measured overlap, not a
    # crossover-frequency boost or an optimizer objective weight.
    balance = (
        1.0 - np.max(magnitudes, axis=0) / magnitude_sum
    ) / (1.0 - 1.0 / len(indices))
    balance = np.clip(balance, 0.0, 1.0)
    overlapping = balance > 0.0
    if not np.any(overlapping):
        return ComplexSummationDiagnostic(
            indices, 0, None, None, None, None, None, None, None, None,
            "insufficient_common_overlap_data",
        )

    frequencies = frequencies[overlapping]
    measured = measured[overlapping]
    predicted = predicted[overlapping]
    magnitude_sum = magnitude_sum[overlapping]
    balance = balance[overlapping]
    predicted_magnitude = np.abs(predicted)
    measured_magnitude = np.abs(measured)

    residual_fraction = np.abs(measured - predicted) / magnitude_sum
    weight_sum = float(np.sum(balance))
    weighted_rms = float(np.sqrt(np.sum(balance * residual_fraction**2) / weight_sum))

    db_floor = np.finfo(np.float64).tiny
    magnitude_error_db = 20.0 * np.log10(
        np.maximum(measured_magnitude, db_floor)
        / np.maximum(predicted_magnitude, db_floor)
    )
    predicted_cancellation = predicted_magnitude / magnitude_sum
    measured_cancellation = measured_magnitude / magnitude_sum
    phase_floor = np.finfo(np.float64).eps * magnitude_sum
    phase_valid = (predicted_magnitude > phase_floor) & (measured_magnitude > phase_floor)
    phase_error = np.rad2deg(np.angle(measured[phase_valid] * np.conj(predicted[phase_valid])))

    return ComplexSummationDiagnostic(
        emitter_indices=indices,
        frequency_bin_count=int(len(frequencies)),
        frequency_min_hz=float(np.min(frequencies)),
        frequency_max_hz=float(np.max(frequencies)),
        weighted_rms_complex_residual_fraction=weighted_rms,
        weighted_median_magnitude_error_db=_weighted_median(magnitude_error_db, balance),
        weighted_median_phase_error_deg=_weighted_median(
            phase_error, balance[phase_valid],
        ),
        weighted_median_predicted_cancellation_ratio=_weighted_median(
            predicted_cancellation, balance,
        ),
        weighted_median_measured_cancellation_ratio=_weighted_median(
            measured_cancellation, balance,
        ),
        weighted_median_overlap_balance=_weighted_median(balance, balance),
        status="available",
    )
