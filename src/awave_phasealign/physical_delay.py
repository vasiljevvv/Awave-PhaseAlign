"""Microphone-derived absolute delay calculation for Awave A10D.

All seven arrival times are measured against the same acoustic timing marker.
No manually entered speaker distances are required. Geometry may be used as an
optional diagnostic elsewhere, but it is not an input to this calculation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

A10D_MAX_DELAY_MS = 15.0


@dataclass(frozen=True)
class PhysicalDelaySolution:
    target_delays_ms: tuple[float, ...]
    relative_arrival_ms: tuple[float, ...]
    geometry_residual_ms: tuple[float, ...] | None
    common_offset_ms: float
    reference_emitter_index: int
    participating_emitter_indices: tuple[int, ...]
    sound_speed_m_s: float | None
    geometry_tolerance_ms: float | None
    arrival_uncertainty_ms: tuple[float, ...] = ()
    measurement_count: int = 0
    method: str = "microphone_arrival"


def derive_acoustic_delay_targets(
    repeated_arrival_times_ms,
    current_delay_ms,
    *,
    participating_emitter_indices: tuple[int, ...] = tuple(range(7)),
    reference_emitter_index: int = 1,
    max_relative_uncertainty_ms: float,
    max_delay_ms: float = A10D_MAX_DELAY_MS,
) -> PhysicalDelaySolution:
    """Derive A10D delays from repeated microphone arrival measurements.

    Input shape is (7 emitters, N repeated captures), N >= 3. Every value is
    the deconvolved acoustic peak latency relative to the same playback sweep
    origin; current DSP delay is included. Per-emitter medians reject isolated
    outliers. The conservative relative uncertainty is the sum of each
    emitter's maximum deviation from its median and the reference's deviation.
    No geometric distance or sound-speed assumption is used.
    """
    samples = np.asarray(repeated_arrival_times_ms, dtype=np.float64)
    current = np.asarray(current_delay_ms, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[0] != 7 or samples.shape[1] < 3:
        raise ValueError("repeated_arrival_times_ms must have shape (7, N), with N >= 3")
    if current.shape != (7,) or not np.all(np.isfinite(current)) or np.any(current < 0) or np.any(current > A10D_MAX_DELAY_MS):
        raise ValueError("all seven current A10D delays must be finite and within 0..15 ms")
    if not np.all(np.isfinite(samples)):
        raise ValueError("all repeated acoustic arrival measurements must be finite")
    if not isinstance(participating_emitter_indices, tuple) or participating_emitter_indices != tuple(range(7)):
        raise ValueError("microphone physical-delay baseline requires all seven emitters in canonical order")
    if type(reference_emitter_index) is not int or reference_emitter_index != 1:
        raise ValueError("right CDT emitter index 1 must remain the timing reference")
    for name, value in (("max_relative_uncertainty_ms", max_relative_uncertainty_ms), ("max_delay_ms", max_delay_ms)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if max_relative_uncertainty_ms <= 0 or not math.isclose(float(max_delay_ms), A10D_MAX_DELAY_MS, rel_tol=0, abs_tol=1e-12):
        raise ValueError("uncertainty limit must be positive and A10D delay range is fixed at 0..15 ms")

    # Remove the already-applied DSP delays before comparing acoustic paths.
    acoustic_paths = samples - current[:, None]
    medians = np.median(acoustic_paths, axis=1)
    deviations = np.max(np.abs(acoustic_paths - medians[:, None]), axis=1)
    reference_deviation = float(deviations[reference_emitter_index])
    relative_uncertainty = deviations + reference_deviation
    relative_uncertainty[reference_emitter_index] = 0.0
    if np.any(relative_uncertainty > float(max_relative_uncertainty_ms) + 1e-12):
        worst = float(np.max(relative_uncertainty))
        raise ValueError(
            "arrival repeatability is insufficient for physical delay calculation: "
            f"worst relative uncertainty {worst:.6f} ms exceeds "
            f"{float(max_relative_uncertainty_ms):.6f} ms"
        )

    relative = medians - medians[reference_emitter_index]
    raw_targets = current[reference_emitter_index] - relative
    lower_common = max(0.0, max(-float(raw_targets[i]) for i in range(7)))
    upper_common = min(A10D_MAX_DELAY_MS - float(raw_targets[i]) for i in range(7))
    if lower_common > upper_common + 1e-12:
        raise ValueError("microphone-derived absolute delays cannot fit the Awave A10D 0..15 ms range")
    targets = raw_targets + lower_common
    if np.any(targets < -1e-9) or np.any(targets > A10D_MAX_DELAY_MS + 1e-9):
        raise ArithmeticError("microphone-derived delay calculation produced an illegal A10D setting")
    return PhysicalDelaySolution(
        target_delays_ms=tuple(float(v) for v in np.clip(targets, 0.0, A10D_MAX_DELAY_MS)),
        relative_arrival_ms=tuple(float(v) for v in relative),
        geometry_residual_ms=None,
        common_offset_ms=float(lower_common),
        reference_emitter_index=reference_emitter_index,
        participating_emitter_indices=tuple(range(7)),
        sound_speed_m_s=None,
        geometry_tolerance_ms=None,
        arrival_uncertainty_ms=tuple(float(v) for v in relative_uncertainty),
        measurement_count=int(samples.shape[1]),
        method="microphone_arrival_median_with_repeatability_bound",
    )
