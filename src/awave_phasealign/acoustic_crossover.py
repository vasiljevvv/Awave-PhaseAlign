"""Validated user-entered acoustic crossover metadata.

These descriptors document the already-tuned acoustic baseline. They are not
DSP instructions and are never applied to, or synthesized into, measured FRFs.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math


@dataclass(frozen=True)
class AcousticFilter:
    """One acoustic HPF or LPF descriptor; slope is expressed in dB/octave."""

    frequency_hz: float
    filter_type: str
    slope_db_oct: float

    def __post_init__(self) -> None:
        if (isinstance(self.frequency_hz, bool)
                or not isinstance(self.frequency_hz, (int, float))
                or not math.isfinite(float(self.frequency_hz))
                or self.frequency_hz <= 0):
            raise ValueError("acoustic filter frequency_hz must be finite and positive")
        if not isinstance(self.filter_type, str) or not self.filter_type.strip():
            raise ValueError("acoustic filter_type must be a non-empty string")
        if (isinstance(self.slope_db_oct, bool)
                or not isinstance(self.slope_db_oct, (int, float))
                or not math.isfinite(float(self.slope_db_oct))
                or self.slope_db_oct <= 0):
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
        if self.hpf is not None and self.lpf is not None:
            if self.hpf.frequency_hz >= self.lpf.frequency_hz:
                raise ValueError("acoustic HPF frequency must be below acoustic LPF frequency")

    def fingerprint(self) -> str:
        """Stable SHA-256 identity for invalidating results after crossover edits."""
        payload = {
            "hpf": _filter_payload(self.hpf),
            "lpf": _filter_payload(self.lpf),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def _filter_payload(item: AcousticFilter | None) -> dict[str, object] | None:
    if item is None:
        return None
    return {
        "frequency_hz": float(item.frequency_hz),
        "filter_type": item.filter_type.strip(),
        "slope_db_oct": float(item.slope_db_oct),
    }
