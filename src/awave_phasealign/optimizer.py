"""Joint relative delay / polarity / A10D phase-rotation search on complex FRFs.

The polarity switch and Phase Rotation are separate DSP controls. Under the
current ideal constant-phase model their effects are mathematically degenerate
in pairs separated by 180 degrees. The optimizer searches the 60 unique net
phase states, then encodes each result canonically: use polarity inversion
when that allows a smaller Phase Rotation angle. This is a mathematical
convention, not a claim about undocumented DSP internals.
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
    allow_polarity_inversion: bool = True,
) -> AlignmentResult:
    """Find joint delay, polarity and A10D Phase Rotation settings.

    Positive delay_ms means delaying target relative to reference.
    A10D Phase Rotation has 60 unique settings: 0, 6, ..., 354 degrees;
    the displayed 360-degree endpoint is equivalent to 0 degrees.

    Polarity inversion is a separate hardware control. With an ideal
    frequency-independent phase rotation, inversion plus angle p is exactly
    equivalent to no inversion plus angle (p + 180) modulo 360. To avoid
    duplicate candidates, only the 60 unique net phase states are searched.
    The returned state uses inversion for net phases >= 180 degrees and
    subtracts 180 degrees from Phase Rotation. Set allow_polarity_inversion
    false to prohibit use of the polarity switch.

    This equivalence must not be interpreted as proof that the DSP firmware
    implements both controls identically. Hardware transfer characteristics
    remain unverified.

    Coherence is a [0, 1] per-bin reliability weight, not a measurement-quality
    gate. Inputs must be calibrated, time-consistent complex FRFs.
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
    if (not np.isfinite(delay_min_ms) or not np.isfinite(delay_max_ms)
            or not np.isfinite(delay_step_ms) or delay_step_ms <= 0
            or delay_min_ms > delay_max_ms):
        raise ValueError("invalid delay search range or step")
    if phase_step_deg != 6:
        raise ValueError("Awave A10D Phase Rotation is fixed at 6-degree increments")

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
    weight_sum = float(np.sum(weights))
    if not np.isfinite(weight_sum) or weight_sum <= 0:
        raise ValueError("usable frequency bins have zero total weight")
    weights /= weight_sum

    delay_values = np.arange(
        delay_min_ms, delay_max_ms + delay_step_ms * 0.5, delay_step_ms
    )
    net_phase_values = np.arange(0, 360, 6, dtype=int)
    best = (-np.inf, 0.0, 0, False)
    tiny = np.finfo(float).tiny
    denominator = (amp_ref + amp_tgt) ** 2

    for delay_ms in delay_values:
        time_factor = np.exp(-2j * np.pi * f * (delay_ms / 1000.0))
        delayed = tgt * time_factor
        for net_phase_deg in net_phase_values:
            inverted = bool(allow_polarity_inversion and net_phase_deg >= 180)
            phase_deg = int(net_phase_deg - 180 if inverted else net_phase_deg)
            aligned = delayed * np.exp(1j * np.deg2rad(net_phase_deg))
            efficiency = np.abs(ref + aligned) ** 2 / np.maximum(denominator, tiny)
            score = float(np.sum(weights * efficiency))
            if score > best[0]:
                best = (score, float(delay_ms), phase_deg, inverted)

    score, delay_ms, phase_deg, inverted = best
    confidence = "high" if score >= 0.90 else "moderate" if score >= 0.75 else "low"
    return AlignmentResult(
        delay_ms=delay_ms,
        phase_rotation_deg=phase_deg,
        polarity_inverted=inverted,
        score=score,
        confidence=confidence,
        evaluated_candidates=len(delay_values) * len(net_phase_values),
    )
