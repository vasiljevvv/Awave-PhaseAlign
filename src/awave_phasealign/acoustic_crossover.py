"""Validated acoustic crossover metadata and conservative FRF trend diagnostics.
The metadata describes an already-tuned REW baseline, never a DSP command.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from collections.abc import Sequence

import numpy as np


@dataclass(frozen=True)
class AcousticFilter:
    """One acoustic HPF or LPF descriptor; slope is expressed in dB/octave."""
    frequency_hz: float
    filter_type: str
    slope_db_oct: float

    def __post_init__(self) -> None:
        if (isinstance(self.frequency_hz, bool) or not isinstance(self.frequency_hz, (int, float))
                or not math.isfinite(float(self.frequency_hz)) or self.frequency_hz <= 0):
            raise ValueError("acoustic filter frequency_hz must be finite and positive")
        if not isinstance(self.filter_type, str) or not self.filter_type.strip():
            raise ValueError("acoustic filter_type must be a non-empty string")
        if (isinstance(self.slope_db_oct, bool) or not isinstance(self.slope_db_oct, (int, float))
                or not math.isfinite(float(self.slope_db_oct)) or self.slope_db_oct <= 0):
            raise ValueError("acoustic filter slope_db_oct must be finite and positive")


@dataclass(frozen=True)
class AcousticCrossoverConfig:
    """Acoustic HPF/LPF for one physical emitter; None means explicitly OFF."""
    hpf: AcousticFilter | None = None
    lpf: AcousticFilter | None = None

    def __post_init__(self) -> None:
        if self.hpf is not None and not isinstance(self.hpf, AcousticFilter):
            raise TypeError("hpf must be AcousticFilter or None (OFF)")
        if self.lpf is not None and not isinstance(self.lpf, AcousticFilter):
            raise TypeError("lpf must be AcousticFilter or None (OFF)")
        if self.hpf is not None and self.lpf is not None and self.hpf.frequency_hz >= self.lpf.frequency_hz:
            raise ValueError("acoustic HPF frequency must be below acoustic LPF frequency")

    def fingerprint(self) -> str:
        payload = {"hpf": _filter_payload(self.hpf), "lpf": _filter_payload(self.lpf)}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(encoded.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class CrossoverTrendDiagnostic:
    """Measured broad-side trend around one declared acoustic filter."""
    emitter_index: int
    filter_kind: str
    declared_frequency_hz: float
    filter_type: str
    declared_slope_db_oct: float
    lower_side_median_db: float | None
    upper_side_median_db: float | None
    expected_direction_delta_db: float | None
    lower_side_bin_count: int
    upper_side_bin_count: int
    status: str


def _filter_payload(item: AcousticFilter | None) -> dict[str, object] | None:
    if item is None:
        return None
    return {
        "frequency_hz": float(item.frequency_hz),
        "filter_type": item.filter_type.strip(),
        "slope_db_oct": float(item.slope_db_oct),
    }


def acoustic_crossover_system_fingerprint(configs: Sequence[AcousticCrossoverConfig]) -> str:
    """Stable identity for the ordered seven-emitter crossover baseline."""
    if len(configs) != 7 or any(not isinstance(item, AcousticCrossoverConfig) for item in configs):
        raise ValueError("exactly seven acoustic crossover configurations are required")
    encoded = json.dumps([item.fingerprint() for item in configs], separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def diagnose_acoustic_crossover_trends(
    frequency_hz: np.ndarray,
    magnitude_db: np.ndarray,
    valid_masks: np.ndarray,
    configs: Sequence[AcousticCrossoverConfig],
) -> tuple[CrossoverTrendDiagnostic, ...]:
    """Screen broad measured level trends on either side of each declared filter.

    Flanks are [fc/2, fc/sqrt(2)] and [fc*sqrt(2), 2*fc]. At least three valid
    bins are required per side. This directional screen does not estimate filter
    order, cutoff attenuation or acoustic slope. Driver, cabin and interference
    effects remain in the measurement. An opposing trend is a review warning,
    not proof of an incorrect filter or faulty wiring.
    """
    f = np.asarray(frequency_hz, dtype=np.float64)
    levels = np.asarray(magnitude_db, dtype=np.float64)
    masks = np.asarray(valid_masks)
    if f.ndim != 1 or len(f) < 3 or not np.all(np.isfinite(f)):
        raise ValueError("frequency_hz must be finite 1D with at least three bins")
    if np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError("frequency_hz must be positive and strictly increasing")
    if levels.shape != (7, len(f)):
        raise ValueError("magnitude_db must have shape [7, len(frequency_hz)]")
    if masks.shape != levels.shape or masks.dtype != np.bool_:
        raise ValueError("valid_masks must be boolean and match magnitude_db")
    if len(configs) != 7 or any(not isinstance(x, AcousticCrossoverConfig) for x in configs):
        raise ValueError("exactly seven acoustic crossover configurations are required")

    diagnostics: list[CrossoverTrendDiagnostic] = []
    root_two = math.sqrt(2.0)
    for emitter_index, config in enumerate(configs):
        for kind, descriptor in (("HPF", config.hpf), ("LPF", config.lpf)):
            if descriptor is None:
                continue
            fc = float(descriptor.frequency_hz)
            lower_region = (f >= fc / 2.0) & (f <= fc / root_two)
            upper_region = (f >= fc * root_two) & (f <= fc * 2.0)
            valid = masks[emitter_index] & np.isfinite(levels[emitter_index])
            lower = levels[emitter_index, lower_region & valid]
            upper = levels[emitter_index, upper_region & valid]
            lower_count, upper_count = len(lower), len(upper)
            if lower_count < 3 or upper_count < 3:
                lower_median = float(np.median(lower)) if lower_count else None
                upper_median = float(np.median(upper)) if upper_count else None
                delta, status = None, "insufficient_data"
            else:
                lower_median, upper_median = float(np.median(lower)), float(np.median(upper))
                delta = upper_median - lower_median if kind == "HPF" else lower_median - upper_median
                status = ("trend_supports_declared_filter" if delta > 0.0 else
                          "trend_opposes_declared_filter" if delta < 0.0 else "no_directional_trend")
            diagnostics.append(CrossoverTrendDiagnostic(
                emitter_index, kind, fc, descriptor.filter_type.strip(),
                float(descriptor.slope_db_oct), lower_median, upper_median, delta,
                lower_count, upper_count, status,
            ))
    return tuple(diagnostics)
