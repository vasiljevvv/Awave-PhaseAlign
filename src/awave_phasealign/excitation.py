"""Deterministic, band-limited excitation synthesis.

The module is independent of audio devices, UI, and DSP routing. Levels are
peak digital full-scale values; they are not SPL or loudspeaker-safety limits.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ProbeSpec:
    sample_rate: int
    duration_s: float
    low_hz: float
    high_hz: float
    peak_level_dbfs: float = -36.0
    sweep: str = "log"
    fade_duration_s: float = 0.020

    def validate(self) -> None:
        if (not isinstance(self.sample_rate, (int, np.integer))
                or isinstance(self.sample_rate, bool) or self.sample_rate < 8_000):
            raise ValueError("sample_rate must be an integer of at least 8000 Hz")
        numeric_fields = (
            ("duration_s", self.duration_s),
            ("low_hz", self.low_hz),
            ("high_hz", self.high_hz),
            ("peak_level_dbfs", self.peak_level_dbfs),
            ("fade_duration_s", self.fade_duration_s),
        )
        for name, value in numeric_fields:
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))):
                raise ValueError(f"{name} must be a real numeric value")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.duration_s <= 0:
            raise ValueError("duration_s must be positive")
        if not (0 < self.low_hz < self.high_hz < self.sample_rate / 2):
            raise ValueError("probe band must be positive, ordered, and below Nyquist")
        if self.duration_s * self.low_hz < 3.0:
            raise ValueError("duration must cover at least three cycles at the lower band edge")
        if not (-120.0 <= self.peak_level_dbfs <= 0.0):
            raise ValueError("peak_level_dbfs must be in [-120, 0] dBFS")
        if self.sweep not in {"log", "linear"}:
            raise ValueError("sweep must be 'log' or 'linear'")
        if not (0 <= self.fade_duration_s <= self.duration_s / 2):
            raise ValueError("fade_duration_s must be non-negative and no more than half duration")
        if round(self.duration_s * self.sample_rate) < 8:
            raise ValueError("probe duration produces too few samples")


@dataclass(frozen=True)
class GeneratedProbe:
    samples: np.ndarray
    sample_rate: int
    duration_s: float
    low_hz: float
    high_hz: float
    peak_level_dbfs: float
    rms_dbfs: float
    crest_factor_db: float
    sweep: str


def _edge_fade(count: int, fade_count: int) -> np.ndarray:
    window = np.ones(count, dtype=np.float64)
    if fade_count <= 0:
        return window
    # Raised-cosine ramps have zero amplitude at both ends and unity at
    # the interior boundary. The fade length is exact and deterministic.
    ramp = 0.5 - 0.5 * np.cos(
        np.pi * np.arange(fade_count, dtype=np.float64) / max(fade_count - 1, 1)
    )
    window[:fade_count] = ramp
    window[-fade_count:] = ramp[::-1]
    return window


def generate_probe(spec: ProbeSpec) -> GeneratedProbe:
    """Generate an exactly sized, edge-tapered linear/log sine sweep.

    The instantaneous sweep frequency remains between the requested endpoints.
    A finite-duration window necessarily has spectral sidelobes, so the declared
    band is not a brick-wall spectral mask.
    """
    spec.validate()
    sample_count = int(round(spec.duration_s * spec.sample_rate))
    t = np.arange(sample_count, dtype=np.float64) / spec.sample_rate
    duration = sample_count / spec.sample_rate
    if spec.sweep == "log":
        log_ratio = math.log(spec.high_hz / spec.low_hz)
        phase = (
            2.0 * np.pi * spec.low_hz * duration / log_ratio
            * np.expm1(t * log_ratio / duration)
        )
    else:
        slope = (spec.high_hz - spec.low_hz) / duration
        phase = 2.0 * np.pi * (
            spec.low_hz * t + 0.5 * slope * t * t
        )

    raw = np.sin(phase)
    fade_count = int(round(spec.fade_duration_s * spec.sample_rate))
    raw *= _edge_fade(sample_count, fade_count)
    raw_peak = float(np.max(np.abs(raw)))
    if not math.isfinite(raw_peak) or raw_peak <= np.finfo(np.float64).tiny:
        raise ValueError("generated probe has no usable signal energy")
    target_peak = 10.0 ** (spec.peak_level_dbfs / 20.0)
    samples = raw * (target_peak / raw_peak)
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(np.square(samples))))
    if (not np.all(np.isfinite(samples)) or peak > 1.0 + 1e-12
            or rms <= 0.0):
        raise RuntimeError("generated probe is non-finite, silent, or clips")

    # Immutable bytes backing prevents accidental mutation by downstream code.
    immutable = np.frombuffer(samples.tobytes(order="C"), dtype=np.float64)
    return GeneratedProbe(
        samples=immutable,
        sample_rate=int(spec.sample_rate),
        duration_s=sample_count / spec.sample_rate,
        low_hz=float(spec.low_hz),
        high_hz=float(spec.high_hz),
        peak_level_dbfs=20.0 * math.log10(peak),
        rms_dbfs=20.0 * math.log10(rms),
        crest_factor_db=20.0 * math.log10(peak / rms),
        sweep=spec.sweep,
    )


def generate_timing_marker(
    *, sample_rate: int, duration_s: float, low_hz: float, high_hz: float,
    peak_level_dbfs: float = -15.0,
) -> GeneratedProbe:
    """Generate a raised-cosine-tapered linear chirp for acoustic timing reference."""
    spec = ProbeSpec(
        sample_rate=sample_rate,
        duration_s=duration_s,
        low_hz=low_hz,
        high_hz=high_hz,
        peak_level_dbfs=peak_level_dbfs,
        sweep="linear",
        fade_duration_s=duration_s / 2,
    )
    # ProbeSpec validates the sample rate, duration, band, level, and fade.
    # A half-duration raised-cosine fade at each end forms a symmetric taper.
    return generate_probe(spec)
