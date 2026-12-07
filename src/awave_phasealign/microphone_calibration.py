"""Validated USB microphone frequency-response calibration.

The accepted text format is a UTF-8 table with frequency in Hz, magnitude
correction in dB, and an optional third phase-correction column in degrees.
Rows may be comma-, semicolon-, tab-, or whitespace-delimited. A file's exact
bytes and the selected 0/90-degree orientation are retained in its identity.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from importlib import resources
from pathlib import Path
import re

import numpy as np

from .signal_protocol import ComplexFrequencyResponse


_MAX_FILE_BYTES = 2 * 1024 * 1024
_MAX_POINTS = 100_000
_SCHEMA = "awave-microphone-calibration-v1"


class MicrophoneCalibrationError(ValueError):
    """A microphone calibration file cannot be safely interpreted."""


@dataclass(frozen=True)
class MicrophoneCalibration:
    """Immutable calibration curve and provenance for one mic orientation."""

    source_name: str
    orientation_deg: int
    frequencies_hz: tuple[float, ...]
    magnitude_db: tuple[float, ...]
    phase_deg: tuple[float, ...] | None
    source_sha256: str
    fingerprint: str
    sensitivity_dbfs_per_pa: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source_name, str) or not self.source_name.strip():
            raise ValueError("source_name must be a non-empty string")
        if type(self.orientation_deg) is not int or self.orientation_deg not in {0, 90}:
            raise ValueError("orientation_deg must be exactly 0 or 90")
        f = np.asarray(self.frequencies_hz, dtype=np.float64)
        m = np.asarray(self.magnitude_db, dtype=np.float64)
        if (f.ndim != 1 or len(f) < 3 or m.shape != f.shape
                or not np.all(np.isfinite(f)) or not np.all(np.isfinite(m))
                or np.any(f <= 0) or np.any(np.diff(f) <= 0)):
            raise ValueError("calibration grid must contain at least three finite, increasing positive frequencies")
        if self.phase_deg is not None:
            p = np.asarray(self.phase_deg, dtype=np.float64)
            if p.shape != f.shape or not np.all(np.isfinite(p)):
                raise ValueError("phase correction must be finite and match the frequency grid")
        if not re.fullmatch(r"[0-9a-f]{64}", self.source_sha256):
            raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
        if not re.fullmatch(r"[0-9a-f]{64}", self.fingerprint):
            raise ValueError("fingerprint must be a lowercase SHA-256 digest")
        if self.sensitivity_dbfs_per_pa is not None and not np.isfinite(self.sensitivity_dbfs_per_pa):
            raise ValueError("sensitivity_dbfs_per_pa must be finite when supplied")

    @property
    def has_phase_correction(self) -> bool:
        return self.phase_deg is not None

    @property
    def frequency_range_hz(self) -> tuple[float, float]:
        return self.frequencies_hz[0], self.frequencies_hz[-1]

    def interpolate(self, frequencies_hz: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Interpolate corrections logarithmically; extrapolation is forbidden."""
        target = np.asarray(frequencies_hz, dtype=np.float64)
        if target.ndim != 1 or not np.all(np.isfinite(target)):
            raise MicrophoneCalibrationError("requested frequency grid must be a finite one-dimensional array")
        valid = target > 0
        if not np.any(valid):
            raise MicrophoneCalibrationError("requested frequency grid contains no positive frequencies")
        source_f = np.asarray(self.frequencies_hz, dtype=np.float64)
        requested = target[valid]
        if (np.min(requested) < source_f[0] or np.max(requested) > source_f[-1]):
            raise MicrophoneCalibrationError(
                f"measurement FRF extends outside calibration range "
                f"{source_f[0]:g}–{source_f[-1]:g} Hz; extrapolation is not allowed"
            )
        log_source = np.log10(source_f)
        log_target = np.log10(requested)
        magnitude = np.full(target.shape, np.nan, dtype=np.float64)
        magnitude[valid] = np.interp(log_target, log_source, self.magnitude_db)
        phase = None
        if self.phase_deg is not None:
            source_phase = np.unwrap(np.deg2rad(np.asarray(self.phase_deg, dtype=np.float64)))
            phase = np.full(target.shape, np.nan, dtype=np.float64)
            phase[valid] = np.rad2deg(np.interp(log_target, log_source, source_phase))
        return magnitude, phase

    def correct_response(self, response: ComplexFrequencyResponse) -> ComplexFrequencyResponse:
        """Divide a measured complex FRF by the microphone's complex response.

        If the calibration file has no phase column, only magnitude is corrected;
        measured phase is preserved. Invalid FRF bins remain invalid.
        """
        if not isinstance(response, ComplexFrequencyResponse):
            raise TypeError("response must be a ComplexFrequencyResponse")
        f = np.asarray(response.frequencies_hz, dtype=np.float64)
        h = np.asarray(response.transfer, dtype=np.complex128)
        valid = np.asarray(response.valid_bins, dtype=bool)
        if (f.ndim != 1 or h.shape != f.shape or valid.shape != f.shape
                or not np.all(np.isfinite(f)) or np.any(np.diff(f) <= 0)):
            raise MicrophoneCalibrationError("measured FRF arrays are inconsistent")
        correction_db, correction_phase = self.interpolate(f[valid])
        correction = np.power(10.0, correction_db / 20.0).astype(np.complex128)
        if correction_phase is not None:
            correction *= np.exp(1j * np.deg2rad(correction_phase))
        corrected = np.full(h.shape, np.nan + 1j * np.nan, dtype=np.complex128)
        corrected[valid] = h[valid] / correction
        magnitude = np.full(f.shape, np.nan, dtype=np.float64)
        magnitude[valid] = 20.0 * np.log10(np.maximum(np.abs(corrected[valid]), 1e-15))
        phase = np.full(f.shape, np.nan, dtype=np.float64)
        indices = np.flatnonzero(valid)
        if len(indices):
            splits = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
            for run in splits:
                if len(run):
                    phase[run] = np.rad2deg(np.unwrap(np.angle(corrected[run])))
        arrays = (f.copy(), corrected, magnitude, phase, valid.copy())
        for array in arrays:
            array.setflags(write=False)
        return ComplexFrequencyResponse(
            frequencies_hz=arrays[0], transfer=arrays[1], magnitude_db=arrays[2],
            phase_deg=arrays[3], time_origin_samples=float(response.time_origin_samples),
            valid_bins=arrays[4],
        )


def parse_microphone_calibration(
    content: str | bytes,
    *,
    source_name: str,
    orientation_deg: int,
) -> MicrophoneCalibration:
    """Parse and validate a calibration table without guessing its orientation."""
    if type(orientation_deg) is not int or orientation_deg not in {0, 90}:
        raise MicrophoneCalibrationError("select microphone calibration orientation 0° or 90°")
    if isinstance(content, bytes):
        raw = content
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise MicrophoneCalibrationError("calibration file must be UTF-8 text") from exc
    elif isinstance(content, str):
        text = content
        raw = content.encode("utf-8")
    else:
        raise TypeError("content must be UTF-8 text or bytes")
    if not raw or len(raw) > _MAX_FILE_BYTES:
        raise MicrophoneCalibrationError("calibration file is empty or exceeds the 2 MiB limit")

    metadata: dict[str, str] = {}
    rows: list[list[float]] = []
    column_count: int | None = None
    header_seen = False
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(("#", "!", "*")):
            item = line[1:].strip()
            if "=" in item:
                key, value = item.split("=", 1)
                metadata[key.strip().lower().replace(" ", "_")] = value.strip()
            continue
        fields = [part for part in re.split(r"[,;\s]+", line) if part]
        try:
            values = [float(part) for part in fields]
        except ValueError:
            lowered = line.lower()
            # REW text export used by the supplied EM-01 files:
            #   X    Y
            #   Hz   dB
            # followed by two numeric columns.
            if not header_seen and re.fullmatch(r"x\s+y", lowered):
                header_seen = True
                continue
            unit_header = re.fullmatch(r"(hz|khz)\s+db", lowered)
            if header_seen and not rows and unit_header:
                metadata["frequency_unit"] = unit_header.group(1)
                continue
            if not header_seen and "freq" in lowered and ("db" in lowered or "spl" in lowered):
                header_seen = True
                continue
            raise MicrophoneCalibrationError(f"unrecognized text at line {line_number}")")
        if len(values) not in {2, 3}:
            raise MicrophoneCalibrationError(f"line {line_number} must contain 2 or 3 numeric columns")
        if column_count is None:
            column_count = len(values)
        elif len(values) != column_count:
            raise MicrophoneCalibrationError("calibration rows use inconsistent column counts")
        if len(rows) >= _MAX_POINTS:
            raise MicrophoneCalibrationError("calibration file contains too many frequency points")
        rows.append(values)

    if len(rows) < 3:
        raise MicrophoneCalibrationError("calibration needs at least three frequency points")
    frequency_unit = metadata.get("frequency_unit", "hz").strip().lower()
    if frequency_unit not in {"hz", "khz"}:
        raise MicrophoneCalibrationError("frequency_unit must be Hz or kHz")
    phase_unit = metadata.get("phase_unit", "deg").strip().lower()
    if phase_unit not in {"deg", "degree", "degrees", "rad", "radian", "radians"}:
        raise MicrophoneCalibrationError("phase_unit must be degrees or radians")
    values = np.asarray(rows, dtype=np.float64)
    frequencies = values[:, 0] * (1000.0 if frequency_unit == "khz" else 1.0)
    magnitude = values[:, 1]
    phase = values[:, 2] if values.shape[1] == 3 else None
    if phase is not None and phase_unit in {"rad", "radian", "radians"}:
        phase = np.rad2deg(phase)
    if (not np.all(np.isfinite(values)) or np.any(frequencies <= 0)
            or np.any(np.diff(frequencies) <= 0)):
        raise MicrophoneCalibrationError("frequency grid must be finite, positive and strictly increasing")

    declared_orientation = metadata.get("orientation_deg", metadata.get("orientation"))
    if declared_orientation is not None:
        match = re.search(r"-?\d+", declared_orientation)
        if match is None or int(match.group()) != orientation_deg:
            raise MicrophoneCalibrationError("selected orientation conflicts with the calibration file metadata")
    sensitivity = None
    for key in ("sensitivity_dbfs_per_pa", "sensitivity_dbfs_pa"):
        if key in metadata:
            try:
                sensitivity = float(metadata[key])
            except ValueError as exc:
                raise MicrophoneCalibrationError("microphone sensitivity metadata is not numeric") from exc
            if not np.isfinite(sensitivity):
                raise MicrophoneCalibrationError("microphone sensitivity metadata must be finite")
            break

    source_digest = sha256(raw).hexdigest()
    identity = {
        "schema": _SCHEMA,
        "source_sha256": source_digest,
        "orientation_deg": orientation_deg,
        "frequency_unit": frequency_unit,
        "phase_unit": phase_unit,
        "columns": int(values.shape[1]),
        "sensitivity_dbfs_per_pa": sensitivity,
    }
    fingerprint = sha256(json.dumps(
        identity, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return MicrophoneCalibration(
        source_name=str(source_name),
        orientation_deg=orientation_deg,
        frequencies_hz=tuple(float(x) for x in frequencies),
        magnitude_db=tuple(float(x) for x in magnitude),
        phase_deg=None if phase is None else tuple(float(x) for x in phase),
        source_sha256=source_digest,
        fingerprint=fingerprint,
        sensitivity_dbfs_per_pa=sensitivity,
    )


def load_microphone_calibration(
    path: str | Path,
    *,
    orientation_deg: int,
) -> MicrophoneCalibration:
    """Load a bounded UTF-8 calibration file from disk and fingerprint exact bytes."""
    source = Path(path)
    try:
        if source.stat().st_size > _MAX_FILE_BYTES:
            raise MicrophoneCalibrationError("calibration file exceeds the 2 MiB limit")
        content = source.read_bytes()
    except OSError as exc:
        raise MicrophoneCalibrationError(f"cannot read calibration file: {exc}") from exc
    return parse_microphone_calibration(
        content, source_name=source.name, orientation_deg=orientation_deg,
    )


def load_builtin_em01_calibration(*, orientation_deg: int) -> MicrophoneCalibration:
    """Load the supplied EM-01 0° or 90° correction curve bundled with the app.

    Orientation is deliberately explicit: the two supplied curves are not
    interchangeable. These files contain magnitude correction only, not
    microphone sensitivity or phase calibration.
    """
    if type(orientation_deg) is not int or orientation_deg not in {0, 90}:
        raise MicrophoneCalibrationError("select EM-01 orientation 0° or 90°")
    filename = f"2614211459_{orientation_deg}.txt"
    try:
        content = resources.files("awave_phasealign").joinpath(
            "resources", "microphone_calibration", filename,
        ).read_bytes()
    except OSError as exc:
        raise MicrophoneCalibrationError(
            f"bundled EM-01 {orientation_deg}° calibration resource is unavailable"
        ) from exc
    return parse_microphone_calibration(
        content, source_name=filename, orientation_deg=orientation_deg,
    )
