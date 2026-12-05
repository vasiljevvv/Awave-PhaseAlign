"""Digital all-pass models and bounded A10D-style AP parameter search.

The equations here are candidate textbook digital all-pass sections, NOT a
verified model of the A10D firmware. Hardware transfer must be measured before
these predictions are treated as device settings.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class AllPassSetting:
    order: int
    frequency_hz: float
    q: float | None
    invert: bool = False

@dataclass(frozen=True)
class AllPassAlignmentResult:
    delay_ms: float
    phase_rotation_deg: int
    allpass: AllPassSetting | None
    score: float
    confidence: str
    evaluated_candidates: int


def _validate_frequency(frequency_hz, sample_rate_hz):
    f = np.asarray(frequency_hz, dtype=float)
    if f.ndim != 1 or f.size == 0 or not np.all(np.isfinite(f)):
        raise ValueError("frequency_hz must be a non-empty finite 1-D array")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be finite and positive")
    if np.any(f < 0) or np.any(f >= sample_rate_hz / 2):
        raise ValueError("frequencies must be in [0, Nyquist)")
    return f


def allpass_response(frequency_hz, sample_rate_hz: float, *, order: int,
                     frequency_center_hz: float, q: float | None = None,
                     invert: bool = False) -> np.ndarray:
    """Return unity-magnitude digital AP response; this is a model candidate."""
    f = _validate_frequency(frequency_hz, sample_rate_hz)
    if not np.isfinite(frequency_center_hz) or not (0 < frequency_center_hz < sample_rate_hz / 2):
        raise ValueError("frequency_center_hz must be between 0 and Nyquist")
    w = 2.0 * np.pi * f / sample_rate_hz
    z1 = np.exp(-1j * w)
    if order == 1:
        if q is not None:
            raise ValueError("Q is not applicable to first-order all-pass")
        t = np.tan(np.pi * frequency_center_hz / sample_rate_hz)
        a = (t - 1.0) / (t + 1.0)
        response = (a + z1) / (1.0 + a * z1)
    elif order == 2:
        if q is None or not np.isfinite(q) or q <= 0:
            raise ValueError("second-order all-pass requires finite Q > 0")
        omega = 2.0 * np.pi * frequency_center_hz / sample_rate_hz
        alpha = np.sin(omega) / (2.0 * q)
        c = np.cos(omega)
        b0, b1, b2 = 1.0-alpha, -2.0*c, 1.0+alpha
        a0, a1, a2 = 1.0+alpha, -2.0*c, 1.0-alpha
        response = (b0 + b1*z1 + b2*z1**2) / (a0 + a1*z1 + a2*z1**2)
    else:
        raise ValueError("order must be 1 or 2")
    return -response if invert else response


def optimize_allpass_alignment(frequency_hz, reference, target, *, band_hz,
                               sample_rate_hz: float, coherence=None,
                               frequency_candidates_hz=None,
                               q_candidates=(0.5, 0.70710678, 1.0, 1.5, 2.0),
                               delay_candidates_ms=(0.0,),
                               phase_candidates_deg=tuple(range(0, 360, 6)),
                               include_bypass=True) -> AllPassAlignmentResult:
    """Brute-force one AP section, delay and A10D 6-degree phase control."""
    f = np.asarray(frequency_hz, dtype=float)
    ref, tgt = np.asarray(reference, complex), np.asarray(target, complex)
    if f.ndim != 1 or ref.shape != f.shape or tgt.shape != f.shape or f.size < 3:
        raise ValueError("frequency and complex response arrays must match (N >= 3)")
    if not np.all(np.isfinite(f)) or np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError("frequency_hz must be finite, positive and strictly increasing")
    if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(tgt)):
        raise ValueError("responses must be finite")
    lo, hi = band_hz
    if not (0 < lo < hi < sample_rate_hz / 2):
        raise ValueError("band_hz must be positive, ordered and below Nyquist")
    if coherence is None:
        coh = np.ones(f.size)
    else:
        coh = np.asarray(coherence, dtype=float)
        if coh.shape != f.shape or not np.all(np.isfinite(coh)) or np.any((coh < 0) | (coh > 1)):
            raise ValueError("coherence must match frequency and lie in [0, 1]")
    mask = (f >= lo) & (f <= hi) & (np.abs(ref) > 0) & (np.abs(tgt) > 0) & (coh > 0)
    if np.count_nonzero(mask) < 3:
        raise ValueError("fewer than three usable bins in selected band")
    f, ref, tgt, coh = f[mask], ref[mask], tgt[mask], coh[mask]
    weights = coh * np.sqrt(np.abs(ref) * np.abs(tgt))
    weights /= np.sum(weights)
    if frequency_candidates_hz is None:
        frequency_candidates_hz = np.geomspace(lo, hi, 31)
    fc = np.asarray(frequency_candidates_hz, dtype=float)
    if fc.ndim != 1 or fc.size == 0 or not np.all(np.isfinite(fc)) or np.any((fc <= 0) | (fc >= sample_rate_hz/2)):
        raise ValueError("frequency candidates must be finite, positive and below Nyquist")
    delays = np.asarray(delay_candidates_ms, dtype=float)
    phases = np.asarray(phase_candidates_deg, dtype=int)
    if delays.ndim != 1 or delays.size == 0 or not np.all(np.isfinite(delays)):
        raise ValueError("delay candidates must be a non-empty finite sequence")
    if phases.ndim != 1 or phases.size == 0 or np.any((phases < 0) | (phases > 354) | (phases % 6 != 0)):
        raise ValueError("phase candidates must be A10D values 0..354 in 6-degree steps")
    amp_sum = (np.abs(ref) + np.abs(tgt))**2
    best_score, best_setting, best_delay, best_phase = -np.inf, None, 0.0, 0
    evaluated = 0
    sections = [None] if include_bypass else []
    sections += [AllPassSetting(1, float(x), None, inv) for x in fc for inv in (False, True)]
    sections += [AllPassSetting(2, float(x), float(q), inv) for x in fc for q in q_candidates for inv in (False, True)]
    for setting in sections:
        ap = np.ones(f.size, complex) if setting is None else allpass_response(
            f, sample_rate_hz, order=setting.order, frequency_center_hz=setting.frequency_hz,
            q=setting.q, invert=setting.invert)
        for delay in delays:
            delayed = tgt * np.exp(-2j*np.pi*f*(delay/1000.0)) * ap
            for phase in phases:
                aligned = delayed * np.exp(1j*np.deg2rad(int(phase)))
                score = float(np.sum(weights * (np.abs(ref+aligned)**2 / amp_sum)))
                evaluated += 1
                if score > best_score:
                    best_score, best_setting, best_delay, best_phase = score, setting, float(delay), int(phase)
    confidence = "high" if best_score >= .90 else "moderate" if best_score >= .75 else "low"
    return AllPassAlignmentResult(best_delay, best_phase, best_setting, best_score, confidence, evaluated)
