"""Geometry-checked absolute delay derivation for Awave A10D.

Arrival times must be measured on one shared timeline and represent direct
acoustic arrivals. They include the currently applied DSP delay. Distances
are from each emitter acoustic centre to the listening microphone position.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

A10D_MAX_DELAY_MS = 15.0
DEFAULT_SOUND_SPEED_M_S = 343.0


@dataclass(frozen=True)
class PhysicalDelaySolution:
    target_delays_ms: tuple[float, ...]
    relative_arrival_ms: tuple[float, ...]
    geometry_residual_ms: tuple[float, ...]
    common_offset_ms: float
    reference_emitter_index: int
    participating_emitter_indices: tuple[int, ...]
    sound_speed_m_s: float
    geometry_tolerance_ms: float


def derive_physical_delay_targets(
    arrival_times_ms,
    current_delay_ms,
    distances_m,
    *,
    participating_emitter_indices: tuple[int, ...] = tuple(range(7)),
    reference_emitter_index: int = 1,
    sound_speed_m_s: float = DEFAULT_SOUND_SPEED_M_S,
    geometry_tolerance_ms: float,
    max_delay_ms: float = A10D_MAX_DELAY_MS,
) -> PhysicalDelaySolution:
    """Derive absolute DSP delays from common-clock arrivals and geometry.

    The non-DSP acoustic path time is measured arrival minus current DSP delay.
    All participating arrivals are aligned to the reference arrival. A
    non-negative common offset is added to the group only when needed to keep
    every absolute setting inside the A10D 0..15 ms range.
    """
    arrivals = np.asarray(arrival_times_ms, dtype=np.float64)
    current = np.asarray(current_delay_ms, dtype=np.float64)
    distances = np.asarray(distances_m, dtype=np.float64)
    if arrivals.shape != (7,) or current.shape != (7,) or distances.shape != (7,):
        raise ValueError("arrival_times_ms, current_delay_ms and distances_m must each contain seven emitters")
    if not isinstance(participating_emitter_indices, tuple) or not participating_emitter_indices:
        raise ValueError("participating_emitter_indices must be a non-empty tuple")
    if any(type(i) is not int or not 0 <= i < 7 for i in participating_emitter_indices):
        raise ValueError("participating emitter indices must be integers from 0 through 6")
    if len(set(participating_emitter_indices)) != len(participating_emitter_indices):
        raise ValueError("participating emitter indices must be unique")
    if type(reference_emitter_index) is not int or reference_emitter_index not in participating_emitter_indices:
        raise ValueError("reference emitter must belong to the participating group")
    indices = participating_emitter_indices
    if not np.all(np.isfinite(arrivals[list(indices)])):
        raise ValueError("participating arrival times must be finite and measured on one shared timeline")
    if not np.all(np.isfinite(current)) or np.any(current < 0.0) or np.any(current > max_delay_ms):
        raise ValueError("all current A10D delays must be finite and within 0..15 ms")
    if not np.all(np.isfinite(distances[list(indices)])) or np.any(distances[list(indices)] <= 0.0):
        raise ValueError("participating acoustic-centre distances must be finite and positive")
    for name, value in (("sound_speed_m_s", sound_speed_m_s),
                        ("geometry_tolerance_ms", geometry_tolerance_ms),
                        ("max_delay_ms", max_delay_ms)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if sound_speed_m_s <= 0.0 or geometry_tolerance_ms < 0.0 or max_delay_ms <= 0.0:
        raise ValueError("sound speed and maximum delay must be positive; geometry tolerance cannot be negative")
    if not math.isclose(float(max_delay_ms), A10D_MAX_DELAY_MS, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Awave A10D absolute delay limit is fixed at 15 ms")

    acoustic_path_ms = arrivals - current
    reference = reference_emitter_index
    relative_arrival = acoustic_path_ms - acoustic_path_ms[reference]
    geometric_relative = (distances - distances[reference]) / float(sound_speed_m_s) * 1000.0
    residual = relative_arrival - geometric_relative
    worst_error = float(np.max(np.abs(residual[list(indices)])))
    if worst_error > float(geometry_tolerance_ms) + 1e-12:
        raise ValueError(
            "measured acoustic arrival conflicts with speaker geometry: "
            f"maximum relative-path residual {worst_error:.6f} ms exceeds "
            f"the explicit {float(geometry_tolerance_ms):.6f} ms tolerance"
        )

    raw_targets = current.copy()
    reference_arrival = arrivals[reference]
    for index in indices:
        raw_targets[index] = current[index] + reference_arrival - arrivals[index]
    lower_common = max(0.0, max(-float(raw_targets[i]) for i in indices))
    upper_common = min(float(max_delay_ms) - float(raw_targets[i]) for i in indices)
    if lower_common > upper_common + 1e-12:
        raise ValueError(
            "physically aligned delays cannot fit the A10D 0..15 ms range "
            "with the selected reference and participating group"
        )
    common_offset = lower_common
    targets = raw_targets.copy()
    for index in indices:
        targets[index] += common_offset
    if any(targets[i] < -1e-9 or targets[i] > max_delay_ms + 1e-9 for i in indices):
        raise ArithmeticError("physical delay derivation produced an illegal A10D setting")
    targets = np.clip(targets, 0.0, max_delay_ms)
    return PhysicalDelaySolution(
        target_delays_ms=tuple(float(v) for v in targets),
        relative_arrival_ms=tuple(float(v) for v in relative_arrival),
        geometry_residual_ms=tuple(float(v) for v in residual),
        common_offset_ms=float(common_offset),
        reference_emitter_index=reference,
        participating_emitter_indices=indices,
        sound_speed_m_s=float(sound_speed_m_s),
        geometry_tolerance_ms=float(geometry_tolerance_ms),
    )
