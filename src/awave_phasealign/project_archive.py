"""Versioned A10D project container bundling workflow state and measurement sessions.

The container is a ZIP file with JSON project metadata and nested .awavesq
session archives. Session payloads retain their own checksums and validation.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Iterable
import zipfile

from .guided_workflow import GuidedWorkflow, WorkflowAction, WorkflowStage
from .session import MeasurementSession
from .session_archive import (
    SessionArchiveError, load_measurement_session, save_measurement_session,
)

_FORMAT = "awave-phasealign-a10d-project"
_VERSION = 1
_MAX_PROJECT_BYTES = 2 * 1024 * 1024 * 1024
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_MAX_SESSIONS = 32


class ProjectArchiveError(ValueError):
    """The A10D project container is invalid, unsupported or inconsistent."""


@dataclass(frozen=True)
class A10DProject:
    """Restored UI-independent project state."""

    name: str
    workflow: GuidedWorkflow
    sessions: tuple[MeasurementSession, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("project name must be a non-empty string")
        if not isinstance(self.workflow, GuidedWorkflow):
            raise TypeError("workflow must be a GuidedWorkflow")
        if not isinstance(self.sessions, tuple) or any(
            not isinstance(item, MeasurementSession) for item in self.sessions
        ):
            raise TypeError("sessions must be a tuple of MeasurementSession instances")
        speaker_ids = [item.speaker_id for item in self.sessions]
        if len(speaker_ids) != len(set(speaker_ids)):
            raise ValueError("project session speaker IDs must be unique")
        if any(
            item._guided_workflow is not None and item._guided_workflow is not self.workflow
            for item in self.sessions
        ):
            raise ValueError("guided measurement sessions must reference the project's exact workflow object")


def _stage_to_dict(stage: WorkflowStage) -> dict:
    return {
        "stage_id": stage.stage_id,
        "title": stage.title,
        "auto_confirm_if_unchanged": stage.auto_confirm_if_unchanged,
        "actions": [
            {
                "action_id": action.action_id,
                "key": action.key,
                "category": action.category,
                "instruction": action.instruction,
                "desired_value": action.desired_value,
            }
            for action in stage.actions
        ],
    }


def _stages_from_dict(raw_stages: object) -> tuple[WorkflowStage, ...]:
    if not isinstance(raw_stages, list) or not raw_stages:
        raise ProjectArchiveError("project workflow stage definitions are missing")
    stages = []
    try:
        for raw in raw_stages:
            if not isinstance(raw, dict) or not isinstance(raw.get("actions"), list):
                raise ValueError("stage definition is invalid")
            actions = tuple(WorkflowAction(
                action_id=item["action_id"],
                key=item["key"],
                category=item["category"],
                instruction=item["instruction"],
                desired_value=item["desired_value"],
            ) for item in raw["actions"] if isinstance(item, dict))
            if len(actions) != len(raw["actions"]):
                raise ValueError("stage action definition is invalid")
            stages.append(WorkflowStage(
                stage_id=raw["stage_id"],
                title=raw["title"],
                actions=actions,
                auto_confirm_if_unchanged=raw.get("auto_confirm_if_unchanged", False),
            ))
        return tuple(stages)
    except (KeyError, TypeError, ValueError) as exc:
        raise ProjectArchiveError(f"project workflow definitions are invalid: {exc}") from exc


def save_a10d_project(
    path: str | os.PathLike,
    *,
    project: A10DProject | None = None,
    workflow: GuidedWorkflow | None = None,
    sessions: Iterable[MeasurementSession] | None = None,
    name: str | None = None,
) -> Path:
    """Atomically save workflow definitions/state and all supplied sessions.

    Either pass an A10DProject or pass workflow, sessions and name explicitly.
    """
    if project is not None:
        if not isinstance(project, A10DProject):
            raise TypeError("project must be an A10DProject or None")
        if any(value is not None for value in (workflow, sessions, name)):
            raise ValueError("pass either project or explicit workflow/sessions/name")
        workflow, sessions, name = project.workflow, project.sessions, project.name
    if not isinstance(workflow, GuidedWorkflow):
        raise TypeError("workflow must be a GuidedWorkflow")
    if sessions is None:
        sessions = ()
    session_list = tuple(sessions)
    if len(session_list) > _MAX_SESSIONS or any(
        not isinstance(item, MeasurementSession) for item in session_list
    ):
        raise ValueError(f"project supports at most {_MAX_SESSIONS} measurement sessions")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("project name must be a non-empty string")
    speaker_ids = [item.speaker_id for item in session_list]
    if len(speaker_ids) != len(set(speaker_ids)):
        raise ValueError("project session speaker IDs must be unique")
    if any(
        item._guided_workflow is not None and item._guided_workflow is not workflow
        for item in session_list
    ):
        raise ValueError("guided measurement sessions must reference the project's exact workflow object")

    destination = Path(path)
    if not destination.name:
        raise ValueError("project path must name a file")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent,
    )
    try:
        with os.fdopen(fd, "w+b") as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                session_entries = []
                with tempfile.TemporaryDirectory(prefix="awave-project-") as temp_dir:
                    for index, session in enumerate(session_list):
                        entry_name = f"sessions/session-{index:03d}.awavesq"
                        session_path = Path(temp_dir) / f"session-{index:03d}.awavesq"
                        save_measurement_session(session, session_path)
                        archive.write(session_path, entry_name, compress_type=zipfile.ZIP_STORED)
                        session_entries.append({
                            "speaker_id": session.speaker_id,
                            "archive": entry_name,
                            "guided_workflow_required": session._guided_workflow is not None,
                        })
                manifest = {
                    "format": _FORMAT,
                    "version": _VERSION,
                    "name": name.strip(),
                    "workflow_stages": [_stage_to_dict(stage) for stage in workflow.stages],
                    "workflow_state": workflow.to_dict(),
                    "sessions": session_entries,
                }
                encoded = json.dumps(
                    manifest, ensure_ascii=False, allow_nan=False, sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                if len(encoded) > _MAX_MANIFEST_BYTES:
                    raise ValueError("project manifest exceeds the supported size limit")
                archive.writestr("project.json", encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if Path(temporary_name).stat().st_size > _MAX_PROJECT_BYTES:
            raise ValueError("project archive exceeds the supported size limit")
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    return destination


def load_a10d_project(
    path: str | os.PathLike,
    *,
    expected_context_fingerprint: str | None = None,
    expected_dsp_state_fingerprint: str | None = None,
) -> A10DProject:
    """Load a project and validate every nested measurement archive."""
    source = Path(path)
    try:
        if source.stat().st_size > _MAX_PROJECT_BYTES:
            raise ProjectArchiveError("project archive exceeds the supported size limit")
        with zipfile.ZipFile(source, "r") as archive:
            infos = archive.infolist()
            names = [item.filename for item in infos]
            if len(names) > _MAX_SESSIONS + 1 or len(names) != len(set(names)):
                raise ProjectArchiveError("project archive contains duplicate or excessive entries")
            if "project.json" not in names:
                raise ProjectArchiveError("project archive is missing project.json")
            if (
                sum(item.file_size for item in infos) > _MAX_PROJECT_BYTES
                or any(
                    item.file_size > _MAX_PROJECT_BYTES
                    or item.filename.startswith("/")
                    or "\\\\" in item.filename
                    or ".." in Path(item.filename).parts
                    for item in infos
                )
            ):
                raise ProjectArchiveError("project archive contains an unsafe or oversized entry")
            manifest_info = archive.getinfo("project.json")
            if manifest_info.file_size > _MAX_MANIFEST_BYTES:
                raise ProjectArchiveError("project manifest exceeds the supported size limit")
            manifest = json.loads(archive.read("project.json").decode("utf-8"))
            if not isinstance(manifest, dict):
                raise ProjectArchiveError("project manifest must be an object")
            if manifest.get("format") != _FORMAT or manifest.get("version") != _VERSION:
                raise ProjectArchiveError("unsupported A10D project format or version")
            name = manifest.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ProjectArchiveError("project name is missing")
            stages = _stages_from_dict(manifest.get("workflow_stages"))
            workflow = GuidedWorkflow.from_dict(stages, manifest.get("workflow_state"))
            session_entries = manifest.get("sessions")
            if not isinstance(session_entries, list) or len(session_entries) > _MAX_SESSIONS:
                raise ProjectArchiveError("project session list is invalid")
            expected_names = {"project.json"}
            seen_speakers = set()
            sessions = []
            with tempfile.TemporaryDirectory(prefix="awave-project-load-") as temp_dir:
                for index, entry in enumerate(session_entries):
                    if not isinstance(entry, dict):
                        raise ProjectArchiveError("project session entry is invalid")
                    speaker_id = entry.get("speaker_id")
                    entry_name = entry.get("archive")
                    expected_entry = f"sessions/session-{index:03d}.awavesq"
                    guided_required = entry.get("guided_workflow_required")
                    if (
                        not isinstance(speaker_id, str) or not speaker_id.strip()
                        or speaker_id in seen_speakers or entry_name != expected_entry
                        or not isinstance(guided_required, bool)
                    ):
                        raise ProjectArchiveError("project session identity or archive path is invalid")
                    seen_speakers.add(speaker_id)
                    expected_names.add(entry_name)
                    session_path = Path(temp_dir) / f"session-{index:03d}.awavesq"
                    session_path.write_bytes(archive.read(entry_name))
                    session = load_measurement_session(
                        session_path,
                        guided_workflow=workflow if guided_required else None,
                        expected_context_fingerprint=expected_context_fingerprint,
                        expected_dsp_state_fingerprint=expected_dsp_state_fingerprint,
                        allow_historical_guided_workflow=guided_required,
                    )
                    if session.speaker_id != speaker_id:
                        raise ProjectArchiveError("nested measurement session identity mismatch")
                    sessions.append(session)
            if set(names) != expected_names:
                raise ProjectArchiveError("project archive contains unexpected entries")
        return A10DProject(name=name, workflow=workflow, sessions=tuple(sessions))
    except ProjectArchiveError:
        raise
    except (OSError, zipfile.BadZipFile, KeyError, UnicodeDecodeError, json.JSONDecodeError,
            SessionArchiveError, ValueError, TypeError) as exc:
        raise ProjectArchiveError(f"cannot load A10D project: {exc}") from exc
