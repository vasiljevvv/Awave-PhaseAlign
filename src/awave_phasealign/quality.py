"""Repeatability analysis for independent acoustic measurements."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
import numpy as np

from .signal_protocol import ComplexFrequencyResponse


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
    min_phase_consistency_p05: float = 0.95,
) -> RepeatabilityReport:
    """Compare repeated complex FRFs on their common valid frequency grid.

    The report uses the 95th percentile of magnitude and circular phase
    dispersion, plus the 5th percentile of phase-vector consistency. Bins
    more than min_relative_magnitude_db below the strongest common response
    bin are excluded because phase is ill-conditioned near deep nulls.

    This is a repeatability gate, not classical magnitude-squared coherence.
    It does not replace a noise/SNR or nonlinear-distortion assessment.
    """
    if not isinstance(responses, Sequence) or len(responses) < 2:
        raise ValueError("at least two independent FRF measurements are required")
    thresholds = (
        min_relative_magnitude_db,
        max_magnitude_std_p95_db,
        max_phase_std_p95_deg,
        min_phase_consistency_p05,
    )
    if not all(np.isfinite(value) for value in thresholds):
        raise ValueError("repeatability thresholds must be finite")
    if min_relative_magnitude_db > 0:
        raise ValueError("min_relative_magnitude_db must be zero or negative")
    if max_magnitude_std_p95_db <= 0 or max_phase_std_p95_deg <= 0:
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
    mean_magnitude_db = np.mean(magnitude_db, axis=0)
    relative_floor = float(np.max(mean_magnitude_db[common_valid])) + min_relative_magnitude_db
    common_valid &= mean_magnitude_db >= relative_floor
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
    consistency[common_valid] = np.abs(np.mean(phase_vectors[:, common_valid], axis=0))
    phase_std = np.full(len(frequencies), np.nan, dtype=np.float64)
    phase_std[common_valid] = np.rad2deg(
        np.sqrt(-2.0 * np.log(np.clip(consistency[common_valid], 1e-12, 1.0)))
    )

    mean_transfer = np.full(len(frequencies), np.nan + 1j * np.nan, dtype=np.complex128)
    mean_transfer[common_valid] = np.mean(transfer[:, common_valid], axis=0)
    mag_p95 = float(np.percentile(magnitude_std[common_valid], 95))
    phase_p95 = float(np.percentile(phase_std[common_valid], 95))
    consistency_p05 = float(np.percentile(consistency[common_valid], 5))

    reasons: list[str] = []
    if mag_p95 > max_magnitude_std_p95_db:
        reasons.append("repeated-measurement magnitude spread exceeds the configured limit")
    if phase_p95 > max_phase_std_p95_deg:
        reasons.append("repeated-measurement phase spread exceeds the configured limit")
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
        phase_consistency_p05=consistency_p05,
        accepted=not reasons,
        reasons=tuple(reasons),
    )
