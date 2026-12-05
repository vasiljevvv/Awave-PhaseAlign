"""Joint relative delay / A10D phase-rotation search on measured complex FRFs.

This module does not acquire audio and does not model the undocumented internal
implementation of the A10D phase-rotation control. It searches an ideal constant
phase offset plus a true time delay, using already separated complex responses.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AlignmentResult:
    delay_ms: float
    phase_rotation_deg: int
    polarity_inverted: bool
    score: float
    confidence: str
    evaluated_candidates: int


def _as_1d(name: str, values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    return arr


def optimize_alignment(
    frequency_hz: np.ndarray,
    reference: np.ndarray,
    target: np.ndarray,
    *,
    coherence: np.ndarray | None = None,
    band_hz: tuple[float, float],
    delay_min_ms: float = -10.0,
    delay_max_ms: float = 10.0,
    delay_step_ms: float = 0.05,
    phase_step_deg: int = 6,
    allow_polarity_inversion: bool = False,
) -> AlignmentResult:
    """Find the best joint delay and phase rotation for two complex responses.

    Positive ``delay_ms`` means delaying ``target`` relative to ``reference``.
    The returned phase is always one of 0, 6, ..., 354 degrees. 360 degrees is
    represented as 0 degrees. Polarity is not searched by default because a
    180-degree constant rotation is mathematically degenerate with inversion;
    enable it only for workflows that explicitly need a separate polarity label.

    ``coherence`` is a per-bin [0, 1] reliability weight, not a substitute for
    a proper measurement-quality gate. Frequencies outside ``band_hz`` are
    ignored. Responses must already be complex, calibrated, time-consistent FRFs.
    """
    f = _as_1d("frequency_hz", frequency_hz).astype(float)
    ref = _as_1d("reference", reference).astype(complex)
    tgt = _as_1d("target", target).astype(complex)
    if not (len(f) == len(ref) == len(tgt)) or len(f) < 3:
        raise ValueError("frequency and response arrays must have equal length >= 3")
    if not np.all(np.isfinite(f)) or np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError("frequencies must be finite, positive, and strictly increasing")
    if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(tgt)):
        raise ValueError("complex responses must contain only finite values")
    lo, hi = band_hz
    if not (0 < lo < hi):
        raise ValueError("band_hz must satisfy 0 < low < high")
    if delay_step_ms <= 0 or delay_min_ms > delay_max_ms:
        raise ValueError("invalid delay search range or step")
    if phase_step_deg != 6:
        raise ValueError("Awave A10D phase search is fixed at 6-degree increments")

    mask = (f >= lo) & (f <= hi) & (np.abs(ref) > 0) & (np.abs(tgt) > 0)
    if coherence is None:
        coh = np.ones_like(f)
    else:
        coh = _as_1d("coherence", coherence).astype(float)
        if len(coh) != len(f) or not np.all(np.isfinite(coh)):
            raise ValueError("coherence must match frequency array and be finite")
        if np.any((coh < 0) | (coh > 1)):
            raise ValueError("coherence values must be in [0, 1]")
    mask &= coh > 0
    if np.count_nonzero(mask) < 3:
        raise ValueError("fewer than three usable frequency bins in selected band")

    f, ref, tgt, coh = f[mask], ref[mask], tgt[mask], coh[mask]
    amp_ref, amp_tgt = np.abs(ref), np.abs(tgt)
    weights = coh * np.sqrt(amp_ref * amp_tgt)
    weights /= np.sum(weights)
    delay_values = np.arange(delay_min_ms, delay_max_ms + delay_step_ms * 0.5, delay_step_ms)
    phase_values = np.arange(0, 360, phase_step_deg, dtype=int)
    polarities = (False, True) if allow_polarity_inversion else (False,)

    best = (-np.inf, 0.0, 0, False)
    tiny = np.finfo(float).tiny
    for delay_ms in delay_values:
        time_factor = np.exp(-2j * np.pi * f * (delay_ms / 1000.0))
        for phase_deg in phase_values:
            phase_factor = np.exp(1j * np.deg2rad(phase_deg))
            for inverted in polarities:
                polarity_factor = -1.0 if inverted else 1.0
                aligned = tgt * time_factor * phase_factor * polarity_factor
                numerator = np.abs(ref + aligned) ** 2
                denominator = (amp_ref + amp_tgt) ** 2
                efficiency = numerator / np.maximum(denominator, tiny)
                score = float(np.sum(weights * efficiency))
                if score > best[0]:
                    best = (score, float(delay_ms), int(phase_deg), inverted)

    score, delay_ms, phase_deg, inverted = best
    confidence = "high" if score >= 0.90 else "moderate" if score >= 0.75 else "low"
    return AlignmentResult(
        delay_ms=delay_ms,
        phase_rotation_deg=phase_deg,
        polarity_inverted=inverted,
        score=score,
        confidence=confidence,
        evaluated_candidates=len(delay_values) * len(phase_values) * len(polarities),
    )
