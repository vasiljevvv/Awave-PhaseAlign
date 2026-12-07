"""REW WAV impulse-response exchange with a verifiable timing sidecar.

The WAV contains the measured deconvolved IR as IEEE-float32 mono audio.
The adjacent JSON preserves the IR sample origin, acoustic marker positions,
clock correction and exact excitation identity. A WAV without a matching
sidecar is waveform data only and is never accepted as timing evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

from .signal_protocol import CaptureAnalysis, ProtocolSignal

_FORMAT = "awave-phasealign-rew-ir"
_VERSION = 1
_MAX_WAV_BYTES = 512 * 1024 * 1024
_MAX_SAMPLES = 100_000_000


@dataclass(frozen=True)
class RewImpulseResponse:
    """An accepted IR plus sample-accurate provenance in playback-clock units."""

    impulse_response: np.ndarray
    sample_rate_hz: int
    ir_start_sample: float
    source_ir_start_sample: float
    expected_linear_peak_sample: float
    detected_peak_sample: float
    sweep_start_sample: float
    marker_1_sample: float
    marker_2_sample: float
    marker_1_peak: float
    marker_2_peak: float
    clock_ratio: float
    drift_ppm: float
    capture_sample_rate_hz: int
    nominal_capture_to_playback_ratio: float
    protocol_sweep_start_sample: int
    protocol_sweep_length_samples: int
    protocol_marker_1_sample: int
    protocol_marker_2_sample: int
    protocol_marker_length_samples: int
    sweep_start_hz: float
    sweep_end_hz: float
    sweep_channel: str
    protocol_sha256: str
    timing_reference: str = "CH2_right_CDT"

    def __post_init__(self) -> None:
        ir = np.array(self.impulse_response, dtype=np.float64, copy=True)
        if ir.ndim != 1 or len(ir) < 32 or len(ir) > _MAX_SAMPLES:
            raise ValueError("IR must be a one-dimensional array with 32 to 100,000,000 samples")
        if not np.all(np.isfinite(ir)):
            raise ValueError("IR contains non-finite samples")
        if (isinstance(self.sample_rate_hz, bool) or not isinstance(self.sample_rate_hz, int)
                or self.sample_rate_hz < 8_000):
            raise ValueError("IR sample rate must be an integer >= 8000 Hz")
        if (isinstance(self.capture_sample_rate_hz, bool)
                or not isinstance(self.capture_sample_rate_hz, int)
                or self.capture_sample_rate_hz < 8_000):
            raise ValueError("capture sample rate must be an integer >= 8000 Hz")
        integer_fields = (
            self.protocol_sweep_start_sample, self.protocol_sweep_length_samples,
            self.protocol_marker_1_sample, self.protocol_marker_2_sample,
            self.protocol_marker_length_samples,
        )
        if any(isinstance(v, bool) or not isinstance(v, int) for v in integer_fields):
            raise ValueError("protocol sample positions must be integers")
        if self.protocol_sweep_start_sample < 0 or self.protocol_sweep_length_samples < 1:
            raise ValueError("protocol sweep bounds are invalid")
        if (self.protocol_marker_1_sample < 0
                or self.protocol_marker_2_sample <= self.protocol_marker_1_sample
                or self.protocol_marker_length_samples < 16):
            raise ValueError("protocol marker positions are invalid")
        float_fields = (
            self.ir_start_sample, self.source_ir_start_sample, self.expected_linear_peak_sample,
            self.detected_peak_sample, self.sweep_start_sample,
            self.marker_1_sample, self.marker_2_sample,
            self.marker_1_peak, self.marker_2_peak, self.clock_ratio,
            self.drift_ppm, self.nominal_capture_to_playback_ratio,
            self.sweep_start_hz, self.sweep_end_hz,
        )
        if not all(math.isfinite(float(v)) for v in float_fields):
            raise ValueError("IR timing metadata must be finite")
        if min(self.ir_start_sample, self.source_ir_start_sample, self.expected_linear_peak_sample,
               self.detected_peak_sample, self.sweep_start_sample,
               self.marker_1_sample, self.marker_2_sample) < 0:
            raise ValueError("IR sample positions cannot be negative")
        if not (0 <= self.marker_1_peak <= 1 and 0 <= self.marker_2_peak <= 1):
            raise ValueError("marker peaks must be normalized to [0, 1]")
        if self.source_ir_start_sample > self.detected_peak_sample:
            raise ValueError("source IR window must begin no later than its detected peak")
        expected_origin = self.expected_linear_peak_sample - (self.detected_peak_sample - self.source_ir_start_sample)
        if not math.isclose(self.ir_start_sample, expected_origin, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("exported IR time origin is not aligned to the expected linear peak")
        if self.clock_ratio <= 0 or self.nominal_capture_to_playback_ratio <= 0:
            raise ValueError("clock ratios must be positive")
        if not (0 < self.sweep_start_hz < self.sweep_end_hz < self.sample_rate_hz / 2):
            raise ValueError("sweep frequency band is invalid for the IR sample rate")
        if self.sweep_channel not in {"left", "right", "both"}:
            raise ValueError("sweep channel is invalid")
        if self.timing_reference != "CH2_right_CDT":
            raise ValueError("unsupported acoustic timing reference")
        if (not isinstance(self.protocol_sha256, str) or len(self.protocol_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.protocol_sha256.lower())):
            raise ValueError("protocol_sha256 must be a SHA-256 hex digest")
        ir.setflags(write=False)
        object.__setattr__(self, "impulse_response", ir)

    @property
    def arrival_latency_samples(self) -> float:
        return self.detected_peak_sample - self.expected_linear_peak_sample

    @property
    def ir_start_relative_to_sweep_samples(self) -> float:
        return self.ir_start_sample - self.sweep_start_sample

    @property
    def source_ir_start_relative_to_sweep_samples(self) -> float:
        return self.source_ir_start_sample - self.sweep_start_sample


@dataclass(frozen=True)
class UnreferencedRewWaveform:
    """A WAV imported without our verified sidecar; not timing evidence."""

    samples: np.ndarray
    sample_rate_hz: int
    source_path: str
    timing_evidence: bool = False

    def __post_init__(self) -> None:
        samples = np.array(self.samples, dtype=np.float64, copy=True)
        if samples.ndim != 1 or len(samples) < 2 or not np.all(np.isfinite(samples)):
            raise ValueError("imported WAV must contain finite mono audio")
        if not isinstance(self.sample_rate_hz, int) or self.sample_rate_hz < 8_000:
            raise ValueError("imported WAV sample rate is invalid")
        if self.timing_evidence is not False:
            raise ValueError("an unreferenced WAV cannot be timing evidence")
        samples.setflags(write=False)
        object.__setattr__(self, "samples", samples)



def _windowed_sinc_interpolate(source: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Sample an IR at fractional positions, zero-padding outside its source window."""
    values = np.asarray(source, dtype=np.float64)
    points = np.asarray(positions, dtype=np.float64)
    result = np.zeros(points.shape, dtype=np.float64)
    valid_points = np.isfinite(points) & (points >= 0.0) & (points <= len(values) - 1)
    if not np.any(valid_points):
        return result
    half = 24
    offsets = np.arange(-half, half + 1, dtype=np.int64)
    selected = points[valid_points]
    centers = np.floor(selected).astype(np.int64)
    indices = centers[:, None] + offsets[None, :]
    distance = selected[:, None] - indices
    normalized = distance / half
    inside = np.abs(normalized) < 1.0
    window = np.zeros_like(distance)
    window[inside] = (
        np.i0(8.6 * np.sqrt(1.0 - normalized[inside] ** 2)) / np.i0(8.6)
    )
    weights = np.sinc(distance) * window
    in_bounds = (indices >= 0) & (indices < len(values))
    weights *= in_bounds
    totals = np.sum(weights, axis=1)
    usable = np.abs(totals) > 1e-12
    sampled = np.zeros(len(selected), dtype=np.float64)
    if np.any(usable):
        clipped = np.clip(indices[usable], 0, len(values) - 1)
        sampled[usable] = np.sum(values[clipped] * weights[usable], axis=1) / totals[usable]
    result[valid_points] = sampled
    return result


def build_rew_impulse_response(
    analysis: CaptureAnalysis, protocol: ProtocolSignal,
) -> RewImpulseResponse:
    """Bind the deconvolved IR to both acoustic markers and the exact sweep."""
    if not isinstance(analysis, CaptureAnalysis) or not isinstance(protocol, ProtocolSignal):
        raise TypeError("analysis and protocol must be CaptureAnalysis and ProtocolSignal")
    protocol.validate()
    if not analysis.capture_quality_ready or not analysis.quality_report.accepted:
        raise ValueError("only a quality-accepted capture can produce timing-qualified IR")
    deconv = analysis.deconvolution
    clock = analysis.clock_estimate
    if deconv is None or clock is None or analysis.sweep_start_sample is None:
        raise ValueError("capture is missing deconvolution, clock estimate or sweep origin")
    if deconv.sample_rate != protocol.sample_rate:
        raise ValueError("deconvolved IR and playback protocol sample rates differ")
    ratio = float(clock.capture_samples_per_playback_sample)
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("capture clock ratio is invalid")
    marker_1 = float(clock.marker_1.sample_position) / ratio
    marker_2 = float(clock.marker_2.sample_position) / ratio
    expected_peak = float(analysis.sweep_start_sample + protocol.sweep_length_samples - 1)
    if not math.isclose(float(deconv.expected_linear_peak_sample), expected_peak,
                         rel_tol=0.0, abs_tol=0.5):
        raise ValueError("deconvolution linear peak does not match the protocol sweep origin")
    source_ir = np.asarray(deconv.impulse_response, dtype=np.float64)
    source_start = float(deconv.ir_start_sample)
    detected_peak = float(deconv.detected_peak_sample)
    pre_samples = detected_peak - source_start
    if not (0.0 <= pre_samples < len(source_ir)):
        raise ValueError("deconvolved IR window does not contain its detected peak")
    # REW receives an IR on the common expected-sweep timebase, not the
    # detector-centred diagnostic window. This preserves relative arrival
    # latency in the WAV waveform itself, even though WAV has no sidecar fields.
    exported_origin = expected_peak - pre_samples
    if exported_origin < 0 or detected_peak < expected_peak - pre_samples:
        raise ValueError("IR cannot be represented on a non-negative sweep-relative timebase")
    source_end = source_start + len(source_ir) - 1
    reference_end = exported_origin + len(source_ir) - 1
    exported_end = max(source_end, reference_end)
    exported_count = int(math.ceil(exported_end - exported_origin)) + 1
    exported_positions = exported_origin + np.arange(exported_count, dtype=np.float64)
    aligned_ir = _windowed_sinc_interpolate(source_ir, exported_positions - source_start)
    protocol_bytes = np.asarray(protocol.stereo, dtype="<f8").tobytes(order="C")
    protocol_descriptor = json.dumps({
        "sample_rate": protocol.sample_rate,
        "marker_1_sample": protocol.marker_1_sample,
        "marker_2_sample": protocol.marker_2_sample,
        "sweep_start_sample": protocol.sweep_start_sample,
        "sweep_length_samples": protocol.sweep_length_samples,
        "sweep_channel": protocol.sweep_channel,
        "sweep_start_hz": protocol.sweep_start_frequency_hz,
        "sweep_end_hz": protocol.sweep_end_frequency_hz,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = sha256(protocol_descriptor + b"\0" + protocol_bytes).hexdigest()
    capture_rate = analysis.capture_sample_rate_hz or protocol.sample_rate
    return RewImpulseResponse(
        impulse_response=aligned_ir,
        sample_rate_hz=deconv.sample_rate,
        ir_start_sample=float(exported_origin),
        source_ir_start_sample=source_start,
        expected_linear_peak_sample=float(deconv.expected_linear_peak_sample),
        detected_peak_sample=detected_peak,
        sweep_start_sample=float(analysis.sweep_start_sample),
        marker_1_sample=marker_1,
        marker_2_sample=marker_2,
        marker_1_peak=float(clock.marker_1.normalized_peak),
        marker_2_peak=float(clock.marker_2.normalized_peak),
        clock_ratio=ratio,
        drift_ppm=float(clock.drift_ppm),
        capture_sample_rate_hz=int(capture_rate),
        nominal_capture_to_playback_ratio=float(analysis.nominal_capture_to_playback_ratio),
        protocol_sweep_start_sample=int(protocol.sweep_start_sample),
        protocol_sweep_length_samples=int(protocol.sweep_length_samples),
        protocol_marker_1_sample=int(protocol.marker_1_sample),
        protocol_marker_2_sample=int(protocol.marker_2_sample),
        protocol_marker_length_samples=int(protocol.marker_length_samples),
        sweep_start_hz=float(protocol.sweep_start_frequency_hz),
        sweep_end_hz=float(protocol.sweep_end_frequency_hz),
        sweep_channel=protocol.sweep_channel,
        protocol_sha256=digest,
    )


def _encode_float_wav(samples: np.ndarray, sample_rate_hz: int) -> bytes:
    data = np.asarray(samples, dtype="<f4")
    if data.ndim != 1 or len(data) < 2 or not np.all(np.isfinite(data)):
        raise ValueError("WAV data must be finite mono float32")
    payload = data.tobytes(order="C")
    fmt = struct.pack("<HHIIHH", 3, 1, sample_rate_hz, sample_rate_hz * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _decode_wav(raw: bytes, *, allow_pcm: bool = False) -> tuple[np.ndarray, int, int]:
    if len(raw) < 44 or len(raw) > _MAX_WAV_BYTES or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("file is not a supported RIFF/WAVE file or exceeds the size limit")
    declared = struct.unpack_from("<I", raw, 4)[0]
    if declared + 8 != len(raw):
        raise ValueError("WAV RIFF length does not match the file size")
    offset = 12
    fmt = None
    data = None
    while offset + 8 <= len(raw):
        chunk_id = raw[offset:offset + 4]
        chunk_size = struct.unpack_from("<I", raw, offset + 4)[0]
        start = offset + 8
        end = start + chunk_size
        if end > len(raw):
            raise ValueError("WAV chunk exceeds file bounds")
        if chunk_id == b"fmt ":
            if fmt is not None or chunk_size < 16:
                raise ValueError("WAV format chunk is invalid or duplicated")
            fmt = struct.unpack_from("<HHIIHH", raw, start)
        elif chunk_id == b"data":
            if data is not None:
                raise ValueError("multiple WAV data chunks are unsupported")
            data = raw[start:end]
        offset = end + (chunk_size & 1)
    if offset != len(raw) or fmt is None or data is None:
        raise ValueError("WAV is missing a valid format or data chunk")
    audio_format, channels, rate, byte_rate, align, bits = fmt
    if channels != 1 or rate < 8_000:
        raise ValueError("only mono WAV files with sample rate >= 8000 Hz are supported")
    if align <= 0 or len(data) % align:
        raise ValueError("WAV block alignment or sample data length is invalid")
    if audio_format == 3 and bits == 32 and align == 4 and byte_rate == rate * 4:
        bytes_per_sample = 4
        samples = np.frombuffer(data, dtype="<f4").astype(np.float64)
    elif allow_pcm and audio_format == 1 and bits in {16, 24, 32}:
        bytes_per_sample = bits // 8
        if align != bytes_per_sample or byte_rate != rate * align:
            raise ValueError("PCM WAV block alignment is invalid")
        if bits == 16:
            samples = np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0
        elif bits == 32:
            samples = np.frombuffer(data, dtype="<i4").astype(np.float64) / 2147483648.0
        else:
            octets = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            packed = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
            signed = (packed ^ 0x800000) - 0x800000
            samples = signed.astype(np.float64) / 8388608.0
    else:
        raise ValueError("timing-qualified exchange requires mono IEEE-float32 WAV; external import also accepts PCM16/24/32")
    if len(data) < bytes_per_sample * 2 or len(data) % bytes_per_sample:
        raise ValueError("WAV sample data length is invalid")
    if not np.all(np.isfinite(samples)):
        raise ValueError("WAV contains non-finite samples")
    return samples, int(rate), len(data) // bytes_per_sample


def _canonical_json_bytes(value: dict) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _metadata(capture: RewImpulseResponse, wav_name: str, wav_digest: str) -> dict:
    names = (
        "sample_rate_hz", "ir_start_sample", "source_ir_start_sample", "expected_linear_peak_sample",
        "detected_peak_sample", "sweep_start_sample", "marker_1_sample",
        "marker_2_sample", "marker_1_peak", "marker_2_peak", "clock_ratio",
        "drift_ppm", "capture_sample_rate_hz",
        "nominal_capture_to_playback_ratio", "protocol_sweep_start_sample",
        "protocol_sweep_length_samples", "protocol_marker_1_sample",
        "protocol_marker_2_sample", "protocol_marker_length_samples",
        "sweep_start_hz", "sweep_end_hz", "sweep_channel",
        "protocol_sha256", "timing_reference",
    )
    result = {name: getattr(capture, name) for name in names}
    result.update({
        "format": _FORMAT,
        "version": _VERSION,
        "wav_file": wav_name,
        "wav_sha256": wav_digest,
        "sample_count": len(capture.impulse_response),
        "sample_encoding": "IEEE_FLOAT32_MONO",
        "timing_evidence": True,
        "arrival_latency_samples": capture.arrival_latency_samples,
        "arrival_latency_ms": 1000.0 * capture.arrival_latency_samples / capture.sample_rate_hz,
        "ir_start_relative_to_sweep_samples": capture.ir_start_relative_to_sweep_samples,
        "source_ir_start_relative_to_sweep_samples": capture.source_ir_start_relative_to_sweep_samples,
        "wav_time_origin_relative_to_expected_peak_samples": capture.ir_start_sample - capture.expected_linear_peak_sample,
        "wav_time_origin_reference": "expected_linear_peak_minus_IR_pre_window",
        "marker_1_relative_to_sweep_samples": capture.marker_1_sample - capture.sweep_start_sample,
        "marker_2_relative_to_sweep_samples": capture.marker_2_sample - capture.sweep_start_sample,
    })
    return result


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def export_rew_ir_bundle(
    capture: RewImpulseResponse, wav_path: str | os.PathLike,
) -> tuple[Path, Path]:
    """Write mono IEEE-float32 WAV plus SHA-256-bound JSON timing sidecar."""
    if not isinstance(capture, RewImpulseResponse):
        raise TypeError("capture must be a RewImpulseResponse")
    destination = Path(wav_path)
    if destination.suffix.lower() != ".wav":
        raise ValueError("IR export destination must use the .wav extension")
    wav_bytes = _encode_float_wav(capture.impulse_response, capture.sample_rate_hz)
    sidecar = destination.with_suffix(destination.suffix + ".json")
    manifest = _metadata(capture, destination.name, sha256(wav_bytes).hexdigest())
    manifest["metadata_sha256"] = sha256(_canonical_json_bytes(manifest)).hexdigest()
    json_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write(destination, wav_bytes)
    _atomic_write(sidecar, json_bytes)
    return destination, sidecar


def import_rew_ir_bundle(
    wav_path: str | os.PathLike, metadata_path: str | os.PathLike | None = None,
) -> RewImpulseResponse:
    """Import only a matching WAV/JSON pair; reject detached or altered timing data."""
    source = Path(wav_path)
    sidecar = Path(metadata_path) if metadata_path is not None else source.with_suffix(source.suffix + ".json")
    if not source.is_file() or not sidecar.is_file():
        raise ValueError("timing-qualified import requires both WAV and its JSON sidecar")
    if source.stat().st_size > _MAX_WAV_BYTES:
        raise ValueError("WAV exceeds the supported size limit")
    wav_bytes = source.read_bytes()
    manifest_bytes = sidecar.read_bytes()
    if len(manifest_bytes) > 1_000_000:
        raise ValueError("IR sidecar exceeds the supported size limit")
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("IR sidecar is not valid UTF-8 JSON") from exc
    if (not isinstance(manifest, dict) or manifest.get("format") != _FORMAT
            or manifest.get("version") != _VERSION or manifest.get("timing_evidence") is not True
            or manifest.get("sample_encoding") != "IEEE_FLOAT32_MONO"
            or manifest.get("wav_time_origin_reference") != "expected_linear_peak_minus_IR_pre_window"):
        raise ValueError("unsupported IR sidecar format or missing timing evidence")
    claimed_metadata_digest = manifest.get("metadata_sha256")
    unsigned_manifest = dict(manifest)
    unsigned_manifest.pop("metadata_sha256", None)
    if claimed_metadata_digest != sha256(_canonical_json_bytes(unsigned_manifest)).hexdigest():
        raise ValueError("IR sidecar SHA-256 does not match its metadata")
    if manifest.get("wav_file") != source.name:
        raise ValueError("IR sidecar refers to a different WAV filename")
    if manifest.get("wav_sha256") != sha256(wav_bytes).hexdigest():
        raise ValueError("WAV SHA-256 does not match the timing sidecar")
    samples, rate, count = _decode_wav(wav_bytes)
    if manifest.get("sample_rate_hz") != rate or manifest.get("sample_count") != count:
        raise ValueError("WAV sample rate or frame count differs from the sidecar")
    names = (
        "ir_start_sample", "source_ir_start_sample", "expected_linear_peak_sample", "detected_peak_sample",
        "sweep_start_sample", "marker_1_sample", "marker_2_sample",
        "marker_1_peak", "marker_2_peak", "clock_ratio", "drift_ppm",
        "capture_sample_rate_hz", "nominal_capture_to_playback_ratio",
        "protocol_sweep_start_sample", "protocol_sweep_length_samples",
        "protocol_marker_1_sample", "protocol_marker_2_sample",
        "protocol_marker_length_samples", "sweep_start_hz", "sweep_end_hz",
        "sweep_channel", "protocol_sha256", "timing_reference",
    )
    fields = {name: manifest[name] for name in names if name in manifest}
    if len(fields) != len(names):
        raise ValueError("IR sidecar is missing required timing fields")
    capture = RewImpulseResponse(
        impulse_response=samples, sample_rate_hz=rate, **fields,
    )
    checks = (
        math.isclose(float(manifest.get("arrival_latency_samples", math.nan)),
                     capture.arrival_latency_samples, rel_tol=0.0, abs_tol=1e-8),
        math.isclose(float(manifest.get("ir_start_relative_to_sweep_samples", math.nan)),
                     capture.ir_start_relative_to_sweep_samples, rel_tol=0.0, abs_tol=1e-8),
        math.isclose(float(manifest.get("source_ir_start_relative_to_sweep_samples", math.nan)),
                     capture.source_ir_start_relative_to_sweep_samples, rel_tol=0.0, abs_tol=1e-8),
        math.isclose(float(manifest.get("wav_time_origin_relative_to_expected_peak_samples", math.nan)),
                     capture.ir_start_sample - capture.expected_linear_peak_sample,
                     rel_tol=0.0, abs_tol=1e-8),
    )
    if not all(checks):
        raise ValueError("derived timing values do not match the sidecar")
    return capture


def import_rew_wav(wav_path: str | os.PathLike) -> UnreferencedRewWaveform:
    """Read an external mono float32 WAV as shape-only data, never as timing proof."""
    source = Path(wav_path)
    if not source.is_file():
        raise ValueError("WAV file does not exist")
    if source.stat().st_size > _MAX_WAV_BYTES:
        raise ValueError("WAV exceeds the supported size limit")
    samples, rate, _ = _decode_wav(source.read_bytes(), allow_pcm=True)
    return UnreferencedRewWaveform(samples, rate, str(source), timing_evidence=False)
