"""Safe, versioned persistence for a completed or resumable measurement session.

The archive contains JSON metadata and compressed NumPy arrays. It never uses
pickle; only explicitly registered dataclasses can be reconstructed.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any
import zipfile

import numpy as np

from .acoustic_crossover import AcousticCrossoverConfig, AcousticFilter
from .level_calibration import LevelCalibrationResult, LevelProbeReport
from .linearity import LinearityReport
from .quality import (
    FrequencyBandSnr, FrequencyDependentSnrReport, IrTailReport,
    RepeatabilityReport, SweepSnrReport,
)
from .session import (
    CaptureQualitySnapshot, LinearityCaptureEvidence, MeasurementSession,
    SessionLinearityValidation, SessionRepeatabilityResult,
)
from .signal_protocol import ComplexFrequencyResponse, QualityReport
from .rew_ir_exchange import RewImpulseResponse
from .summation_context import SummationMeasurementContext
from .workflow import MeasurementState, MeasurementWorkflow

_FORMAT = "awave-phasealign-measurement-session"
_VERSION = 1
_MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_MAX_ARRAY_COUNT = 4096
_MAX_ARRAY_ELEMENTS = 100_000_000

_TYPES = {
    cls.__name__: cls for cls in (
        AcousticCrossoverConfig, AcousticFilter, LevelCalibrationResult,
        LevelProbeReport, LinearityReport, FrequencyBandSnr,
        FrequencyDependentSnrReport, IrTailReport, RepeatabilityReport,
        SweepSnrReport, LinearityCaptureEvidence, SessionLinearityValidation,
        SessionRepeatabilityResult, CaptureQualitySnapshot,
        ComplexFrequencyResponse, QualityReport, RewImpulseResponse,
        SummationMeasurementContext,
    )
}
_ENUMS = {"MeasurementState": MeasurementState}


class SessionArchiveError(ValueError):
    """The session archive is invalid, unsupported or inconsistent."""


def _encode(value: Any, arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufc":
            raise TypeError("session archive supports only numeric and boolean arrays")
        if value.size > _MAX_ARRAY_ELEMENTS:
            raise ValueError("session array exceeds the supported element limit")
        key = f"a{len(arrays):06d}"
        arrays[key] = np.ascontiguousarray(value)
        return {"$array": key}
    if isinstance(value, np.generic):
        return _encode(value.item(), arrays)
    if isinstance(value, Enum):
        return {"$enum": type(value).__name__, "value": value.value}
    if is_dataclass(value) and not isinstance(value, type):
        name = type(value).__name__
        if name not in _TYPES:
            raise TypeError(f"unsupported session data type: {name}")
        return {
            "$type": name,
            "fields": {
                item.name: _encode(getattr(value, item.name), arrays)
                for item in fields(value)
            },
        }
    if isinstance(value, tuple):
        return {"$tuple": [_encode(item, arrays) for item in value]}
    if isinstance(value, list):
        return [_encode(item, arrays) for item in value]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("session archive dictionary keys must be strings")
        return {key: _encode(item, arrays) for key, item in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return {"$float": "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"unsupported session archive value: {type(value).__name__}")


def _decode(value: Any, archive_arrays, used_arrays: set[str]) -> Any:
    if isinstance(value, list):
        return [_decode(item, archive_arrays, used_arrays) for item in value]
    if not isinstance(value, dict):
        return value
    if "$array" in value:
        if set(value) != {"$array"}:
            raise SessionArchiveError("invalid array reference")
        key = value["$array"]
        if not isinstance(key, str) or key not in archive_arrays.files:
            raise SessionArchiveError("session archive references a missing array")
        if key in used_arrays:
            raise SessionArchiveError("session archive contains a duplicate array reference")
        used_arrays.add(key)
        array = np.asarray(archive_arrays[key])
        if array.dtype.kind not in "biufc" or array.size > _MAX_ARRAY_ELEMENTS:
            raise SessionArchiveError("session archive contains an unsupported array")
        return array.copy()
    if "$tuple" in value:
        if set(value) != {"$tuple"} or not isinstance(value["$tuple"], list):
            raise SessionArchiveError("invalid tuple value")
        return tuple(_decode(item, archive_arrays, used_arrays) for item in value["$tuple"])
    if "$enum" in value:
        if set(value) != {"$enum", "value"} or value["$enum"] not in _ENUMS:
            raise SessionArchiveError("unsupported enum in session archive")
        try:
            return _ENUMS[value["$enum"]](value["value"])
        except (TypeError, ValueError) as exc:
            raise SessionArchiveError("invalid enum value in session archive") from exc
    if "$float" in value:
        if set(value) != {"$float"}:
            raise SessionArchiveError("invalid non-finite float value")
        marker = value["$float"]
        if marker not in {"nan", "inf", "-inf"}:
            raise SessionArchiveError("invalid non-finite float marker")
        return {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}[marker]
    if "$type" in value:
        if set(value) != {"$type", "fields"} or value["$type"] not in _TYPES:
            raise SessionArchiveError("unsupported data type in session archive")
        cls = _TYPES[value["$type"]]
        raw_fields = value["fields"]
        if not isinstance(raw_fields, dict):
            raise SessionArchiveError("invalid dataclass fields")
        expected = {item.name for item in fields(cls)}
        legacy_quality_fields = {
            "quality_gate_status", "quality_gate_blockers", "quality_gate_warnings",
        }
        legacy_position_fields = {
            "microphone_position_offset_mm", "microphone_position_orientation_deg",
        }
        if cls is CaptureQualitySnapshot:
            missing = expected - set(raw_fields)
            if (set(raw_fields) - expected
                    or missing not in (set(), legacy_quality_fields)):
                raise SessionArchiveError(f"invalid fields for {cls.__name__}")
        elif cls is SummationMeasurementContext:
            missing = expected - set(raw_fields)
            if (set(raw_fields) - expected
                    or missing not in (set(), legacy_position_fields)):
                raise SessionArchiveError(f"invalid fields for {cls.__name__}")
        elif set(raw_fields) != expected:
            raise SessionArchiveError(f"invalid fields for {cls.__name__}")
        decoded = {
            key: _decode(item, archive_arrays, used_arrays)
            for key, item in raw_fields.items()
        }
        if cls is CaptureQualitySnapshot and legacy_quality_fields.issubset(expected - set(raw_fields)):
            decoded["quality_gate_status"] = "accepted" if decoded["accepted"] else "rejected"
            decoded["quality_gate_blockers"] = ()
            decoded["quality_gate_warnings"] = ()
        if cls is SummationMeasurementContext and legacy_position_fields.issubset(expected - set(raw_fields)):
            decoded["microphone_position_offset_mm"] = None
            decoded["microphone_position_orientation_deg"] = None
        try:
            return cls(**decoded)
        except (TypeError, ValueError) as exc:
            raise SessionArchiveError(f"invalid {cls.__name__} data: {exc}") from exc
    return {key: _decode(item, archive_arrays, used_arrays) for key, item in value.items()}


def _raise_invalid_float():
    raise SessionArchiveError("invalid non-finite float marker")


def _session_manifest(session: MeasurementSession, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    workflow = session._workflow
    return {
        "format": _FORMAT,
        "version": _VERSION,
        "session": {
            "speaker_id": session.speaker_id,
            "context_fingerprint": session.context_fingerprint,
            "system_context_fingerprint": session.system_context_fingerprint,
            "channel_group": _encode(session.channel_group, arrays),
            "acoustic_crossover": _encode(session.acoustic_crossover, arrays),
            "summation_context": _encode(session.summation_context, arrays),
            "sweep_channel": session.sweep_channel,
            "routing_fingerprint": session.routing_fingerprint,
            "routing_stage_id": session._routing_stage_id,
            "microphone_calibration_provenance": session.microphone_calibration_provenance,
            "guided_workflow_required": session._guided_workflow is not None,
            "responses": _encode(session.responses, arrays),
            "impulse_responses": _encode(session.impulse_responses, arrays),
            "arrival_times_ms": _encode(session.arrival_times_ms, arrays),
            "capture_quality_history": _encode(session.capture_quality_history, arrays),
            "level_calibration": _encode(session.level_calibration, arrays),
            "repeatability_result": _encode(session.repeatability_result, arrays),
            "linearity_validation": _encode(session.linearity_validation, arrays),
            "workflow": {
                "state": workflow.state.value,
                "routing_confirmed": workflow.routing_confirmed,
                "level_calibration_confirmed": workflow.level_calibration_confirmed,
                "recommendation_confirmed": workflow.recommendation_confirmed,
                "verification_passed": workflow.verification_passed,
                "required_repeats": workflow.required_repeats,
                "completed_repeats": workflow.completed_repeats,
            },
        },
    }


def save_measurement_session(session: MeasurementSession, path: str | os.PathLike) -> Path:
    """Atomically save a session to a ZIP-based .awavesq measurement archive."""
    if not isinstance(session, MeasurementSession):
        raise TypeError("session must be a MeasurementSession")
    destination = Path(path)
    if not destination.name:
        raise ValueError("archive path must name a file")
    arrays: dict[str, np.ndarray] = {}
    manifest = _session_manifest(session, arrays)
    arrays_buffer = BytesIO()
    np.savez_compressed(arrays_buffer, **arrays)
    arrays_bytes = arrays_buffer.getvalue()
    manifest["arrays_sha256"] = sha256(arrays_bytes).hexdigest()
    manifest_bytes = json.dumps(
        manifest, ensure_ascii=False, allow_nan=False, sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(manifest_bytes) > _MAX_MANIFEST_BYTES or len(arrays_bytes) > _MAX_ARCHIVE_BYTES:
        raise ValueError("measurement session is too large to archive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent,
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("manifest.json", manifest_bytes)
                archive.writestr("arrays.npz", arrays_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    return destination


def _calibration_constructor_fields(provenance: object) -> dict:
    """Validate optional provenance; absent means a legacy archive."""
    if provenance is None:
        return {}
    if not isinstance(provenance, dict) or set(provenance) != {
        "fingerprint", "orientation_deg", "source_sha256", "source_name",
    }:
        raise SessionArchiveError("saved microphone calibration provenance is invalid")
    fingerprint, source_sha256 = provenance["fingerprint"], provenance["source_sha256"]
    orientation, source_name = provenance["orientation_deg"], provenance["source_name"]
    valid_digest = lambda value: isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    if (not valid_digest(fingerprint) or not valid_digest(source_sha256)
            or type(orientation) is not int or orientation not in {0, 90}
            or not isinstance(source_name, str) or not source_name.strip()):
        raise SessionArchiveError("saved microphone calibration provenance is malformed")
    return {
        "microphone_calibration_fingerprint": fingerprint,
        "microphone_calibration_orientation_deg": orientation,
        "microphone_calibration_source_sha256": source_sha256,
        "microphone_calibration_source_name": source_name,
    }


def load_measurement_session(
    path: str | os.PathLike,
    *,
    guided_workflow=None,
    expected_context_fingerprint: str | None = None,
    expected_dsp_state_fingerprint: str | None = None,
    allow_historical_guided_workflow: bool = False,
) -> MeasurementSession:
    """Restore a session, optionally binding it to current workflow/DSP state.

    If the saved session depended on GuidedWorkflow routing confirmation, the
    caller must supply the restored workflow object; silently dropping that
    safety gate is not permitted. Project restoration may explicitly set
    allow_historical_guided_workflow=True to load a completed historical
    measurement whose route was legitimately changed by a later workflow
    stage. Any attempt to continue capture still runs the normal route gate.
    """
    if not isinstance(allow_historical_guided_workflow, bool):
        raise TypeError("allow_historical_guided_workflow must be boolean")
    source = Path(path)
    try:
        if source.stat().st_size > _MAX_ARCHIVE_BYTES:
            raise SessionArchiveError("session archive exceeds the supported size limit")
        with zipfile.ZipFile(source, "r") as archive:
            names = archive.namelist()
            if len(names) != 2 or set(names) != {"manifest.json", "arrays.npz"}:
                raise SessionArchiveError("session archive must contain only manifest.json and arrays.npz")
            manifest_info = archive.getinfo("manifest.json")
            arrays_info = archive.getinfo("arrays.npz")
            if manifest_info.file_size > _MAX_MANIFEST_BYTES or arrays_info.file_size > _MAX_ARCHIVE_BYTES:
                raise SessionArchiveError("session archive contains an oversized component")
            manifest_bytes = archive.read("manifest.json")
            arrays_bytes = archive.read("arrays.npz")
    except (OSError, zipfile.BadZipFile, KeyError) as exc:
        raise SessionArchiveError(f"cannot read measurement session archive: {exc}") from exc

    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SessionArchiveError("session archive manifest is not valid UTF-8 JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != _FORMAT:
        raise SessionArchiveError("file is not an Awave PhaseAlign measurement session")
    if manifest.get("version") != _VERSION:
        raise SessionArchiveError(f"unsupported measurement session version: {manifest.get('version')!r}")
    if manifest.get("arrays_sha256") != sha256(arrays_bytes).hexdigest():
        raise SessionArchiveError("measurement session array checksum does not match")

    try:
        with zipfile.ZipFile(BytesIO(arrays_bytes), "r") as inner:
            entries = inner.infolist()
            if (len(entries) > _MAX_ARRAY_COUNT
                    or any(
                        not item.filename.startswith("a")
                        or not item.filename.endswith(".npy")
                        or not item.filename[1:-4].isdigit()
                        or item.file_size > _MAX_ARCHIVE_BYTES
                        for item in entries
                    )
                    or sum(item.file_size for item in entries) > _MAX_ARCHIVE_BYTES):
                raise SessionArchiveError("session array payload exceeds supported limits")
        arrays_archive = np.load(BytesIO(arrays_bytes), allow_pickle=False, max_header_size=64 * 1024)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        raise SessionArchiveError(f"measurement session arrays are invalid: {exc}") from exc

    used_arrays: set[str] = set()
    try:
        payload = _decode(manifest.get("session"), arrays_archive, used_arrays)
        if used_arrays != set(arrays_archive.files):
            raise SessionArchiveError("session archive contains unreferenced arrays")
    finally:
        arrays_archive.close()

    if not isinstance(payload, dict):
        raise SessionArchiveError("measurement session payload is invalid")
    context_fingerprint = payload.get("context_fingerprint")
    if not isinstance(context_fingerprint, str) or not context_fingerprint.strip():
        raise SessionArchiveError("saved measurement context fingerprint is missing")
    if expected_context_fingerprint is not None:
        if not isinstance(expected_context_fingerprint, str) or not expected_context_fingerprint.strip():
            raise ValueError("expected_context_fingerprint must be a non-empty string")
        if context_fingerprint != expected_context_fingerprint:
            raise SessionArchiveError("saved measurement context differs from the requested current context")
    if expected_dsp_state_fingerprint is not None and (
        not isinstance(expected_dsp_state_fingerprint, str)
        or not expected_dsp_state_fingerprint.strip()
    ):
        raise ValueError("expected_dsp_state_fingerprint must be a non-empty string")
    summation_context = payload.get("summation_context")
    if summation_context is not None and not isinstance(summation_context, SummationMeasurementContext):
        raise SessionArchiveError("saved summation context has an unsupported type")
    if expected_dsp_state_fingerprint is not None:
        if (summation_context is None
                or summation_context.dsp_state_fingerprint != expected_dsp_state_fingerprint):
            raise SessionArchiveError("saved measurements belong to a different DSP state")
    guided_required = payload.get("guided_workflow_required")
    if not isinstance(guided_required, bool):
        raise SessionArchiveError("saved GuidedWorkflow requirement flag is invalid")
    if guided_required and guided_workflow is None:
        raise SessionArchiveError("this session requires its GuidedWorkflow to restore routing safety checks")
    if not guided_required and guided_workflow is not None:
        raise SessionArchiveError("a GuidedWorkflow was supplied for a session that was not bound to one")

    state_data = payload.get("workflow")
    if not isinstance(state_data, dict):
        raise SessionArchiveError("saved measurement workflow state is missing")
    try:
        state = MeasurementState(state_data["state"])
        required = state_data["required_repeats"]
        completed = state_data["completed_repeats"]
        flags = (
            state_data["routing_confirmed"],
            state_data["level_calibration_confirmed"],
            state_data["recommendation_confirmed"],
            state_data["verification_passed"],
        )
        if (not isinstance(required, int) or isinstance(required, bool) or required < 2
                or not isinstance(completed, int) or isinstance(completed, bool)
                or not 0 <= completed <= required
                or any(not isinstance(flag, bool) for flag in flags)):
            raise ValueError("invalid workflow counters or flags")
        responses = payload["responses"]
        arrivals = payload["arrival_times_ms"]
        if (not isinstance(responses, tuple) or len(responses) != completed
                or not isinstance(arrivals, tuple) or len(arrivals) != completed):
            raise ValueError("saved response, arrival and workflow counters disagree")
        if any(value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value))
               for value in arrivals):
            raise ValueError("saved acoustic arrival values are invalid")
        session = MeasurementSession(
            payload["speaker_id"],
            context_fingerprint=context_fingerprint,
            required_repeats=required,
            system_context_fingerprint=payload["system_context_fingerprint"],
            channel_group=payload["channel_group"],
            acoustic_crossover=payload["acoustic_crossover"],
            summation_context=summation_context,
            sweep_channel=payload["sweep_channel"],
            routing_fingerprint=payload["routing_fingerprint"],
            guided_workflow=guided_workflow,
            routing_stage_id=payload["routing_stage_id"] if guided_required else None,
            **_calibration_constructor_fields(payload.get("microphone_calibration_provenance")),
        )
        restored_workflow = MeasurementWorkflow(
            session.speaker_id, state=state,
            routing_confirmed=flags[0],
            level_calibration_confirmed=flags[1],
            recommendation_confirmed=flags[2],
            verification_passed=flags[3],
            required_repeats=required,
            completed_repeats=completed,
        )
        session._workflow = restored_workflow
        for response in responses:
            if not isinstance(response, ComplexFrequencyResponse):
                raise ValueError("saved response is not a complex FRF")
            f = np.asarray(response.frequencies_hz, dtype=np.float64)
            h = np.asarray(response.transfer, dtype=np.complex128)
            valid = np.asarray(response.valid_bins, dtype=bool)
            if (f.ndim != 1 or len(f) < 3 or h.shape != f.shape or valid.shape != f.shape
                    or not np.all(np.isfinite(f)) or np.any(f <= 0)
                    or np.any(np.diff(f) <= 0)
                    or not np.all(np.isfinite(h[valid].real))
                    or not np.all(np.isfinite(h[valid].imag))
                    or not math.isfinite(response.time_origin_samples)):
                raise ValueError("saved FRF contains invalid grid, values or phase origin")
            session._series.add(response)
        session._arrival_times_ms = list(arrivals)
        impulse_responses = payload.get("impulse_responses", tuple(None for _ in range(completed)))
        if (not isinstance(impulse_responses, tuple) or len(impulse_responses) != completed
                or any(item is not None and not isinstance(item, RewImpulseResponse)
                       for item in impulse_responses)):
            raise ValueError("saved impulse-response records do not match the repeat count")
        session._impulse_responses = list(impulse_responses)
        quality_history = payload["capture_quality_history"]
        if (not isinstance(quality_history, tuple)
                or len(quality_history) < completed
                or any(not isinstance(item, CaptureQualitySnapshot) for item in quality_history)):
            raise ValueError("saved capture quality history does not match the repeat count")
        session._capture_quality_history = list(quality_history)
        level_calibration = payload["level_calibration"]
        repeatability_result = payload["repeatability_result"]
        linearity_validation = payload["linearity_validation"]
        if level_calibration is not None and not isinstance(level_calibration, LevelCalibrationResult):
            raise ValueError("saved level calibration has an unsupported type")
        if repeatability_result is not None and not isinstance(repeatability_result, SessionRepeatabilityResult):
            raise ValueError("saved repeatability result has an unsupported type")
        if linearity_validation is not None and not isinstance(linearity_validation, SessionLinearityValidation):
            raise ValueError("saved linearity validation has an unsupported type")
        if flags[1] and (level_calibration is None or not level_calibration.accepted):
            raise ValueError("workflow claims accepted level calibration but evidence is missing")
        if state in {
            MeasurementState.RECOMMENDATION, MeasurementState.WAIT_MANUAL_DSP_EDIT,
            MeasurementState.VERIFY_MEASUREMENT, MeasurementState.COMPLETE,
        } and (
            repeatability_result is None or not repeatability_result.accepted
            or repeatability_result.report is None or not repeatability_result.report.accepted
        ):
            raise ValueError("workflow recommendation state lacks accepted repeatability evidence")
        if state is MeasurementState.COMPLETE and not (flags[2] and flags[3]):
            raise ValueError("completed workflow lacks confirmed DSP edit or successful verification")
        if state is MeasurementState.REPEATABILITY_CHECK and completed != required:
            raise ValueError("repeatability check state has an incomplete repeat series")
        if state is MeasurementState.REPEAT_MEASUREMENT and completed >= required:
            raise ValueError("repeat measurement state has already completed all required repeats")
        session._level_calibration = level_calibration
        session._repeatability_result = repeatability_result
        session._linearity_validation = linearity_validation
        if session._repeatability_result is not None:
            report = session._repeatability_result.report
            if report is not None and session.responses:
                if not np.allclose(
                    report.frequencies_hz, session.responses[0].frequencies_hz,
                    rtol=0.0, atol=1e-9,
                ):
                    raise ValueError("saved repeatability metrics use a different FRF frequency grid")
        if session._linearity_validation is not None:
            if (summation_context is None
                    or session._linearity_validation.context_fingerprint != context_fingerprint
                    or session._linearity_validation.reference_path_fingerprint
                    != summation_context.reference_path_fingerprint):
                raise ValueError("saved linearity evidence does not match the session acquisition context")
        if guided_workflow is not None and not allow_historical_guided_workflow:
            session.validate_guided_routing()
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        if isinstance(exc, SessionArchiveError):
            raise
        raise SessionArchiveError(f"saved measurement session is inconsistent: {exc}") from exc
    return session
