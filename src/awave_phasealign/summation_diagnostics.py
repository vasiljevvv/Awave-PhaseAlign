"""Complex-domain validation of measured multi-emitter acoustic summation.

This module compares a simultaneous group measurement with the complex sum of
individual FRFs captured at the same microphone position, reference path,
playback level and unchanged DSP state. It is diagnostic only: it never changes
alignment settings, optimizer weights, or the REW crossover/EQ baseline.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .summation_context import (
    SummationMeasurementContext,
    frequency_grid_fingerprint,
    require_compatible_summation_contexts,
)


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
    common_frequency_bin_count: int = 0
    unweighted_rms_complex_residual_fraction: float | None = None


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.shape != weights.shape:
        raise ValueError("weighted median values and weights must have identical shapes")
    usable = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(usable):
        return None
    selected_values = values[usable]
    selected_weights = weights[usable]
    order = np.argsort(selected_values, kind="stable")
    selected_values = selected_values[order]
    selected_weights = selected_weights[order]
    # Weights are bounded in this module, but normalization also makes this
    # helper safe for callers with very large finite weights.
    selected_weights = selected_weights / np.max(selected_weights)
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
    individual_context: SummationMeasurementContext,
    group_context: SummationMeasurementContext,
) -> ComplexSummationDiagnostic:
    """Compare a simultaneous group capture against its predicted complex sum.

    The caller must supply individual FRFs measured after the same manual DSP
    corrections used during the combined capture. Both capture sets must carry
    matching SummationMeasurementContext values. The context guard checks the
    microphone position, reference path, DSP state, playback-level reference,
    signal chain, system identity and exact frequency-grid identity. Active
    emitter routing is intentionally different and is checked by the protocol.

    Only bins valid in every selected individual FRF and in the combined
    capture are considered. The unweighted RMS residual covers every such bin.
    Overlap-weighted metrics use measured contribution balance: equal
    contributors receive full weight; bins dominated by one emitter approach
    zero weight. This weighting is descriptive, not a crossover-frequency
    boost or optimizer objective weight. No pass/fail threshold is imposed.

    A high residual can indicate non-linear behavior, changed routing/level,
    measurement instability, or a mismatch in reference/time alignment.
    The diagnostic alone cannot identify the cause.
    """
    require_compatible_summation_contexts(individual_context, group_context)

    f = np.asarray(frequency_hz, dtype=np.float64)
    responses = np.asarray(individual_responses, dtype=np.complex128)
    masks = np.asarray(individual_valid_masks)
    combined = np.asarray(measured_combined_response, dtype=np.complex128)
    combined_mask = np.asarray(measured_combined_valid_mask)

    if f.ndim != 1 or len(f) < 3 or not np.all(np.isfinite(f)):
        raise ValueError("frequency_hz must be finite 1D with at least three bins")
    if np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0):
        raise ValueError("frequency_hz must be positive and strictly increasing")
    actual_grid_fingerprint = frequency_grid_fingerprint(f)
    if individual_context.frequency_grid_fingerprint != actual_grid_fingerprint:
        raise ValueError("summation context frequency_grid_fingerprint does not match frequency_hz")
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
    common_count = int(len(frequencies))

    # Scale by the largest real/imaginary component before calculating complex
    # magnitudes. Taking abs(complex) first can overflow for finite components
    # near float64's maximum, even though component-wise scaling is safe.
    component_scale = np.maximum(np.abs(selected.real), np.abs(selected.imag))
    individual_scale = np.max(component_scale, axis=0)
    measured_component_scale = np.maximum(np.abs(measured.real), np.abs(measured.imag))
    # Include the measured group response in the scale so a gross mismatch
    # cannot overflow during measured/scale normalization.
    scale = np.maximum(individual_scale, measured_component_scale)
    nonzero = individual_scale > 0.0
    if not np.any(nonzero):
        return ComplexSummationDiagnostic(
            indices, 0, None, None, None, None, None, None, None, None,
            "insufficient_common_overlap_data",
            common_frequency_bin_count=common_count,
            unweighted_rms_complex_residual_fraction=None,
        )

    selected = selected[:, nonzero]
    measured = measured[nonzero]
    frequencies = frequencies[nonzero]
    scale = scale[nonzero]
    scaled_selected = selected / scale[np.newaxis, :]
    scaled_measured = measured / scale
    scaled_magnitudes = np.abs(scaled_selected)
    magnitude_sum = np.sum(scaled_magnitudes, axis=0)
    predicted = np.sum(scaled_selected, axis=0)

    residual_fraction = np.abs(scaled_measured - predicted) / magnitude_sum
    unweighted_rms = float(np.sqrt(np.mean(residual_fraction**2)))

    # Normalize contribution balance to [0, 1] for any group size >= 2.
    balance = (
        1.0 - np.max(scaled_magnitudes, axis=0) / magnitude_sum
    ) / (1.0 - 1.0 / len(indices))
    balance = np.clip(balance, 0.0, 1.0)
    overlapping = balance > 0.0
    if not np.any(overlapping):
        return ComplexSummationDiagnostic(
            indices, 0, None, None, None, None, None, None, None, None,
            "insufficient_common_overlap_data",
            common_frequency_bin_count=common_count,
            unweighted_rms_complex_residual_fraction=unweighted_rms,
        )

    frequencies = frequencies[overlapping]
    scaled_measured = scaled_measured[overlapping]
    predicted = predicted[overlapping]
    magnitude_sum = magnitude_sum[overlapping]
    balance = balance[overlapping]
    predicted_magnitude = np.abs(predicted)
    measured_magnitude = np.abs(scaled_measured)

    weight_scale = np.max(balance)
    normalized_weights = balance / weight_scale
    weighted_rms = float(np.sqrt(
        np.sum(normalized_weights * residual_fraction[overlapping]**2)
        / np.sum(normalized_weights)
    ))

    db_floor = np.finfo(np.float64).tiny
    magnitude_error_db = 20.0 * (
        np.log10(np.maximum(measured_magnitude, db_floor))
        - np.log10(np.maximum(predicted_magnitude, db_floor))
    )
    predicted_cancellation = predicted_magnitude / magnitude_sum
    measured_cancellation = measured_magnitude / magnitude_sum
    phase_floor = np.finfo(np.float64).eps * magnitude_sum
    phase_valid = (predicted_magnitude > phase_floor) & (measured_magnitude > phase_floor)
    phase_error = np.rad2deg(
        np.angle(scaled_measured[phase_valid] * np.conj(predicted[phase_valid]))
    )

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
        common_frequency_bin_count=common_count,
        unweighted_rms_complex_residual_fraction=unweighted_rms,
    )
