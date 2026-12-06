"""Multi-level linearity diagnostics for complex acoustic FRFs.

The caller must hold microphone position, routing, DSP state, timing reference,
frequency grid, and all non-level settings fixed. Thresholds are explicit inputs:
they must be justified from the system's repeatability and uncertainty budget.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearityReport:
    accepted: bool
    frequencies_hz: np.ndarray
    magnitude_delta_db: np.ndarray
    phase_delta_deg: np.ndarray
    valid_bins: np.ndarray
    failed_bins: np.ndarray
    compared_bin_count: int
    max_abs_magnitude_delta_db: float
    max_abs_phase_delta_deg: float
    rms_magnitude_delta_db: float
    rms_phase_delta_deg: float
    reasons: tuple[str, ...]


def compare_level_responses(
    low_level_frf,
    high_level_frf,
    *,
    low_context_fingerprint: str,
    high_context_fingerprint: str,
    low_reference_fingerprint: str,
    high_reference_fingerprint: str,
    max_magnitude_delta_db: float,
    max_phase_delta_deg: float,
    min_compared_bins: int = 12,
) -> LinearityReport:
    """Compare normalized complex FRFs from two excitation levels.

    Both FRFs must share an identical frequency grid and phase/time origin.
    The two context fingerprints and reference-path fingerprints must match.
    Tolerances are deliberately mandatory rather than guessed by this module;
    choose them from repeated-capture dispersion plus the accepted uncertainty.
    """
    for name, value in (
        ("low_context_fingerprint", low_context_fingerprint),
        ("high_context_fingerprint", high_context_fingerprint),
        ("low_reference_fingerprint", low_reference_fingerprint),
        ("high_reference_fingerprint", high_reference_fingerprint),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if low_context_fingerprint != high_context_fingerprint:
        raise ValueError("multi-level measurements must share the same measurement context")
    if low_reference_fingerprint != high_reference_fingerprint:
        raise ValueError("multi-level measurements must share the same acoustic reference path")

    for name, value in (
        ("max_magnitude_delta_db", max_magnitude_delta_db),
        ("max_phase_delta_deg", max_phase_delta_deg),
    ):
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if (isinstance(min_compared_bins, bool) or not isinstance(min_compared_bins, int)
            or min_compared_bins < 3):
        raise ValueError("min_compared_bins must be an integer >= 3")

    f0 = np.asarray(low_level_frf.frequencies_hz, dtype=np.float64)
    f1 = np.asarray(high_level_frf.frequencies_hz, dtype=np.float64)
    h0 = np.asarray(low_level_frf.transfer, dtype=np.complex128)
    h1 = np.asarray(high_level_frf.transfer, dtype=np.complex128)
    v0 = np.asarray(low_level_frf.valid_bins, dtype=bool)
    v1 = np.asarray(high_level_frf.valid_bins, dtype=bool)
    if (f0.ndim != 1 or len(f0) < 1 or f1.shape != f0.shape
            or not np.array_equal(f0, f1)):
        raise ValueError("multi-level FRFs must use an identical frequency grid")
    if any(x.shape != f0.shape for x in (h0, h1, v0, v1)):
        raise ValueError("FRF arrays must have matching one-dimensional shapes")
    if (not np.all(np.isfinite(f0)) or np.any(f0 < 0)
            or np.any(np.diff(f0) <= 0)
            or not np.all(np.isfinite(h0[v0].real))
            or not np.all(np.isfinite(h0[v0].imag))
            or not np.all(np.isfinite(h1[v1].real))
            or not np.all(np.isfinite(h1[v1].imag))):
        raise ValueError("frequency grid must be finite, non-negative and strictly increasing; valid FRF bins must contain finite values")
    if (not np.isfinite(low_level_frf.time_origin_samples)
            or not np.isfinite(high_level_frf.time_origin_samples)):
        raise ValueError("FRF phase/time origins must be finite")
    if (low_level_frf.time_origin_samples != high_level_frf.time_origin_samples):
        raise ValueError("multi-level FRFs must share the same phase/time origin")

    valid = (
        v0 & v1 & np.isfinite(h0.real) & np.isfinite(h0.imag)
        & np.isfinite(h1.real) & np.isfinite(h1.imag)
        & (np.abs(h0) > np.finfo(float).tiny)
        & (np.abs(h1) > np.finfo(float).tiny)
    )
    count = int(np.count_nonzero(valid))
    magnitude_delta = np.full(f0.shape, np.nan, dtype=np.float64)
    phase_delta = np.full(f0.shape, np.nan, dtype=np.float64)
    if count:
        magnitude_delta[valid] = 20.0 * np.log10(np.abs(h1[valid]) / np.abs(h0[valid]))
        raw_phase = np.rad2deg(np.angle(h1[valid] * np.conj(h0[valid])))
        phase_delta[valid] = (raw_phase + 180.0) % 360.0 - 180.0
    failed = valid & (
        (np.abs(magnitude_delta) > max_magnitude_delta_db)
        | (np.abs(phase_delta) > max_phase_delta_deg)
    )
    reasons = []
    if count < min_compared_bins:
        reasons.append(
            f"insufficient common valid FRF bins: {count} < {min_compared_bins}"
        )
    if np.any(failed):
        reasons.append(
            f"level-dependent response exceeds tolerance in {int(np.count_nonzero(failed))} bins"
        )
    if count:
        max_mag = float(np.max(np.abs(magnitude_delta[valid])))
        max_phase = float(np.max(np.abs(phase_delta[valid])))
        rms_mag = float(np.sqrt(np.mean(np.square(magnitude_delta[valid]))))
        rms_phase = float(np.sqrt(np.mean(np.square(phase_delta[valid]))))
    else:
        max_mag = max_phase = rms_mag = rms_phase = float("nan")
    return LinearityReport(
        accepted=not reasons,
        frequencies_hz=f0.copy(),
        magnitude_delta_db=magnitude_delta,
        phase_delta_deg=phase_delta,
        valid_bins=valid,
        failed_bins=failed,
        compared_bin_count=count,
        max_abs_magnitude_delta_db=max_mag,
        max_abs_phase_delta_deg=max_phase,
        rms_magnitude_delta_db=rms_mag,
        rms_phase_delta_deg=rms_phase,
        reasons=tuple(reasons),
    )
