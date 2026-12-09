"""REW-compatible frequency-response exchange.

FRD/TXT contains frequency, relative/absolute level as explicitly labelled,
and phase in degrees. It does not contain acoustic timing or raw IR evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import re

import numpy as np

from .signal_protocol import ComplexFrequencyResponse


@dataclass(frozen=True)
class RewFrequencyResponse:
    frequencies_hz: np.ndarray
    magnitude_db: np.ndarray
    phase_deg: np.ndarray | None
    level_kind: str
    title: str
    metadata: Mapping[str, str]

    def __post_init__(self) -> None:
        f = np.array(self.frequencies_hz, dtype=np.float64, copy=True)
        m = np.array(self.magnitude_db, dtype=np.float64, copy=True)
        p = None if self.phase_deg is None else np.array(self.phase_deg, dtype=np.float64, copy=True)
        if f.ndim != 1 or len(f) < 5 or m.shape != f.shape:
            raise ValueError("REW response needs at least five frequency/magnitude pairs")
        if p is not None and p.shape != f.shape:
            raise ValueError("phase array must match the frequency grid")
        if (not np.all(np.isfinite(f)) or not np.all(np.isfinite(m))
                or (p is not None and not np.all(np.isfinite(p)))
                or np.any(f <= 0) or np.any(np.diff(f) <= 0)):
            raise ValueError("REW response data must be finite with strictly increasing positive frequencies")
        if self.level_kind not in {"relative_transfer_db", "spl_db"}:
            raise ValueError("level_kind must be relative_transfer_db or spl_db")
        if not isinstance(self.title, str):
            raise TypeError("title must be a string")
        if not isinstance(self.metadata, dict) and not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping of string keys and values")
        metadata = dict(self.metadata)
        if any(not isinstance(key, str) or not isinstance(value, str)
               for key, value in metadata.items()):
            raise TypeError("metadata keys and values must be strings")
        for value in (f, m, p):
            if value is not None:
                value.setflags(write=False)
        object.__setattr__(self, "frequencies_hz", f)
        object.__setattr__(self, "magnitude_db", m)
        object.__setattr__(self, "phase_deg", p)
        object.__setattr__(self, "metadata", MappingProxyType(metadata))


def export_rew_frd(
    response: ComplexFrequencyResponse,
    *,
    title: str,
    metadata: dict[str, str] | None = None,
    level_kind: str = "relative_transfer_db",
) -> str:
    """Create an REW-importable FRD text file without smoothing/resampling."""
    if not isinstance(response, ComplexFrequencyResponse):
        raise TypeError("response must be a ComplexFrequencyResponse")
    if level_kind not in {"relative_transfer_db", "spl_db"}:
        raise ValueError("level_kind must be relative_transfer_db or spl_db")
    f = np.asarray(response.frequencies_hz, dtype=np.float64)
    mag = np.asarray(response.magnitude_db, dtype=np.float64)
    phase = np.asarray(response.phase_deg, dtype=np.float64)
    valid = np.asarray(response.valid_bins, dtype=bool)
    if (f.ndim != 1 or mag.shape != f.shape or phase.shape != f.shape
            or valid.shape != f.shape or not np.all(np.isfinite(f))
            or np.any(np.diff(f) <= 0)):
        raise ValueError("FRF arrays are inconsistent")
    mask = valid & np.isfinite(mag) & np.isfinite(phase) & (f > 0)
    if np.count_nonzero(mask) < 5:
        raise ValueError("at least five valid positive-frequency bins are required by REW")
    lines = [
        "* Awave PhaseAlign - REW frequency response exchange",
        f"* Title: {title}",
        f"* Level kind: {level_kind}",
        "* Magnitude values are not SPL dB unless Level kind is spl_db.",
        f"* Time origin samples: {float(response.time_origin_samples):.12g}",
    ]
    for key, value in sorted((metadata or {}).items()):
        safe_key = re.sub(r"[\r\n*]", " ", str(key))
        safe_value = re.sub(r"[\r\n]", " ", str(value))
        lines.append(f"* {safe_key}: {safe_value}")
    lines.append("* Freq(Hz) SPL(dB) Phase(degrees)")
    lines.extend(
        f"{freq:.12g} {level:.12g} {angle:.12g}"
        for freq, level, angle in zip(f[mask], mag[mask], phase[mask])
    )
    return "\n".join(lines) + "\n"


def export_rew_frd_file(path: str | Path, response: ComplexFrequencyResponse, **kwargs) -> Path:
    destination = Path(path)
    destination.write_text(export_rew_frd(response, **kwargs), encoding="utf-8", newline="\n")
    return destination


def import_rew_frd(content: str | bytes, *, title: str | None = None) -> RewFrequencyResponse:
    """Read generic REW FRD/TXT: frequency, dB, optional phase degrees."""
    if isinstance(content, bytes):
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("REW text file must be UTF-8") from exc
    elif isinstance(content, str):
        text = content
    else:
        raise TypeError("content must be text or bytes")
    metadata: dict[str, str] = {}
    rows: list[tuple[float, float, float | None]] = []
    detected_title = title or ""
    level_kind = "spl_db"
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("*"):
            item = line[1:].strip()
            if ":" in item:
                key, value = item.split(":", 1)
                key = key.strip().lower().replace(" ", "_")
                metadata[key] = value.strip()
                if key == "title" and not detected_title:
                    detected_title = value.strip()
                if key == "level_kind":
                    level_kind = value.strip()
            continue
        # REW ignores non-numeric header lines. We do the same, but reject
        # malformed lines which begin with a numeric token.
        if not re.match(r"^[+-]?(?:\d|\.\d)", line):
            continue
        fields = re.split(r"[,;\t ]+", line)
        fields = [part for part in fields if part]
        if len(fields) not in {2, 3}:
            raise ValueError(
                f"line {line_no} must contain exactly frequency, level and optional phase"
            )
        try:
            values = [float(part) for part in fields]
        except ValueError as exc:
            raise ValueError(f"invalid numeric data at line {line_no}") from exc
        rows.append((values[0], values[1], values[2] if len(values) == 3 else None))
    if len(rows) < 5:
        raise ValueError("REW frequency response requires at least five data rows")
    has_phase = rows[0][2] is not None
    if any((row[2] is not None) != has_phase for row in rows):
        raise ValueError("REW file mixes rows with and without phase")
    frequencies = np.asarray([row[0] for row in rows], dtype=np.float64)
    magnitude = np.asarray([row[1] for row in rows], dtype=np.float64)
    phase = np.asarray([row[2] for row in rows], dtype=np.float64) if has_phase else None
    return RewFrequencyResponse(
        frequencies, magnitude, phase, level_kind, detected_title, metadata,
    )


def rew_response_to_frf(response: RewFrequencyResponse) -> ComplexFrequencyResponse:
    """Convert imported FRD to a display/comparison FRF, not timing evidence."""
    if response.phase_deg is None:
        raise ValueError("phase is absent; a complex FRF cannot be reconstructed")
    transfer = np.power(10.0, response.magnitude_db / 20.0) * np.exp(
        1j * np.deg2rad(response.phase_deg)
    )
    valid = np.ones(transfer.shape, dtype=bool)
    magnitude = response.magnitude_db.copy()
    phase = response.phase_deg.copy()
    for array in (transfer, valid, magnitude, phase):
        array.setflags(write=False)
    return ComplexFrequencyResponse(
        frequencies_hz=response.frequencies_hz,
        transfer=transfer,
        magnitude_db=magnitude,
        phase_deg=phase,
        time_origin_samples=0.0,
        valid_bins=valid,
    )
