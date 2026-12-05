"""Two-input / one-microphone acoustic path identification.

The estimator solves a time-domain MIMO FIR least-squares problem:
 y[n] = sum h_ref[k] x_ref[n-k] + sum h_test[k] x_test[n-k] + noise[n].
Inputs must share a sample timeline; asynchronous clock correction is separate.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

@dataclass(frozen=True)
class MimoFirResult:
    reference_fir: np.ndarray
    test_fir: np.ndarray
    condition_number: float
    residual_rms: float
    output_rms: float
    relative_residual: float
    rank: int
    parameter_count: int
    sample_count: int

def _signal(name: str, values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional signal")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must contain only finite values")
    return x

def _convolution_regressors(x: np.ndarray, taps: int) -> np.ndarray:
    padded = np.pad(x, (taps - 1, 0))
    return sliding_window_view(padded, taps)[:, ::-1]

def identify_two_input_fir(reference_input, test_input, microphone_output, *,
                           taps: int, max_condition_number: float = 1.0e6) -> MimoFirResult:
    """Estimate two acoustic FIR paths from one microphone recording.

    Both excitation streams must be sufficiently independent. No clock-drift,
    clipping, nonlinear-distortion, or time-variation correction is performed.
    """
    xr = _signal("reference_input", reference_input)
    xt = _signal("test_input", test_input)
    y = _signal("microphone_output", microphone_output)
    if not (xr.size == xt.size == y.size):
        raise ValueError("both inputs and microphone output must have equal length")
    if not isinstance(taps, (int, np.integer)) or taps < 1:
        raise ValueError("taps must be a positive integer")
    if y.size <= 2 * taps:
        raise ValueError("recording must contain more than twice the FIR tap count")
    if not np.isfinite(max_condition_number) or max_condition_number <= 1:
        raise ValueError("max_condition_number must be finite and greater than 1")
    if np.sqrt(np.mean(xr*xr)) <= np.finfo(float).eps or np.sqrt(np.mean(xt*xt)) <= np.finfo(float).eps:
        raise ValueError("both excitation inputs must have non-zero energy")

    design = np.concatenate((_convolution_regressors(xr, taps),
                             _convolution_regressors(xt, taps)), axis=1)
    scales = np.sqrt(np.mean(design * design, axis=0))
    if np.any(scales <= np.finfo(float).eps):
        raise ValueError("excitation does not sufficiently excite every FIR tap")
    normalized = design / scales
    singular_values = np.linalg.svd(normalized, compute_uv=False)
    if singular_values.size == 0 or singular_values[-1] <= singular_values[0] * np.finfo(float).eps:
        condition = float("inf")
    else:
        condition = float(singular_values[0] / singular_values[-1])
    if not np.isfinite(condition) or condition > max_condition_number:
        raise ValueError(f"two-input experiment is ill-conditioned (condition number {condition:.3g})")
    normalized_coefficients, _, rank, _ = np.linalg.lstsq(normalized, y, rcond=None)
    if rank != 2 * taps:
        raise ValueError(f"excitation matrix is rank deficient ({rank} of {2*taps})")
    coefficients = normalized_coefficients / scales
    residual = y - design @ coefficients
    residual_rms = float(np.sqrt(np.mean(residual * residual)))
    output_rms = float(np.sqrt(np.mean(y * y)))
    return MimoFirResult(
        reference_fir=coefficients[:taps].copy(),
        test_fir=coefficients[taps:].copy(),
        condition_number=condition,
        residual_rms=residual_rms,
        output_rms=output_rms,
        relative_residual=float(residual_rms / max(output_rms, np.finfo(float).eps)),
        rank=int(rank), parameter_count=2*taps, sample_count=int(y.size),
    )

def fir_frequency_response(fir, sample_rate_hz: float, n_fft: int):
    """Return positive-frequency bins and complex response of an FIR."""
    h = _signal("fir", fir)
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be finite and positive")
    if not isinstance(n_fft, (int, np.integer)) or n_fft < h.size:
        raise ValueError("n_fft must be an integer no smaller than FIR length")
    return np.fft.rfftfreq(int(n_fft), d=1.0/sample_rate_hz), np.fft.rfft(h, n=int(n_fft))
