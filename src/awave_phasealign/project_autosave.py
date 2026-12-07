"""Automatic atomic project checkpoints for accepted measurement/workflow changes.

The coordinator is UI-independent. It attaches to GuidedWorkflow and
MeasurementSession change notifications and rewrites the complete project
container after each durable state transition.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading

from .guided_workflow import GuidedWorkflow
from .project_archive import (
    A10DProject, load_a10d_project, save_a10d_project,
)
from .session import MeasurementSession


class ProjectAutosaveError(RuntimeError):
    """A project checkpoint could not be written to its destination."""


@dataclass(frozen=True)
class ProjectAutosaveStatus:
    path: Path
    dirty: bool
    last_error: str | None
    save_count: int


class A10DProjectAutosave:
    """Persist a project automatically when its workflow or sessions change.

    A failed write never rolls back a measurement already accepted in memory.
    Instead, the manager remains dirty, exposes last_error, and retries on
    flush(). The UI can display this state without interrupting capture.
    """

    def __init__(
        self,
        path: str | Path,
        project: A10DProject,
        *,
        save_on_start: bool = True,
    ) -> None:
        if not isinstance(project, A10DProject):
            raise TypeError("project must be an A10DProject")
        if not isinstance(save_on_start, bool):
            raise TypeError("save_on_start must be boolean")
        self._path = Path(path)
        if not self._path.name:
            raise ValueError("project path must name a file")
        self._project = project
        self._lock = threading.RLock()
        self._dirty = save_on_start
        self._last_error: str | None = None
        self._last_exception: Exception | None = None
        self._save_count = 0
        self._closed = False
        self._listener = self._on_change
        self._project.workflow.add_change_listener(self._listener)
        for session in self._project.sessions:
            session.add_change_listener(self._listener)
        if save_on_start:
            self._write_checkpoint()

    @classmethod
    def create(
        cls,
        path: str | Path,
        *,
        name: str,
        workflow: GuidedWorkflow,
        sessions: tuple[MeasurementSession, ...] = (),
    ) -> "A10DProjectAutosave":
        """Create and immediately persist a new project."""
        return cls(
            path,
            A10DProject(name=name, workflow=workflow, sessions=sessions),
        )

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        expected_context_fingerprint: str | None = None,
        expected_dsp_state_fingerprint: str | None = None,
    ) -> "A10DProjectAutosave":
        """Restore a project and resume automatic checkpointing."""
        project = load_a10d_project(
            path,
            expected_context_fingerprint=expected_context_fingerprint,
            expected_dsp_state_fingerprint=expected_dsp_state_fingerprint,
        )
        return cls(path, project, save_on_start=False)

    @property
    def project(self) -> A10DProject:
        return self._project

    @property
    def path(self) -> Path:
        return self._path

    @property
    def dirty(self) -> bool:
        return self._dirty

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def save_count(self) -> int:
        return self._save_count

    @property
    def status(self) -> ProjectAutosaveStatus:
        return ProjectAutosaveStatus(
            path=self._path,
            dirty=self._dirty,
            last_error=self._last_error,
            save_count=self._save_count,
        )

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("project autosave manager is closed")

    def _on_change(self, _source, _event: str) -> None:
        with self._lock:
            if self._closed:
                return
            self._dirty = True
            self._write_checkpoint()

    def _write_checkpoint(self) -> bool:
        try:
            save_a10d_project(self._path, project=self._project)
        except Exception as exc:
            self._dirty = True
            self._last_exception = exc
            self._last_error = f"{type(exc).__name__}: {exc}"
            return False
        self._dirty = False
        self._last_exception = None
        self._last_error = None
        self._save_count += 1
        return True

    def flush(self) -> Path:
        """Write a checkpoint now; raise if the destination is unavailable."""
        with self._lock:
            self._ensure_open()
            if self._dirty or not self._path.is_file():
                if not self._write_checkpoint():
                    raise ProjectAutosaveError(
                        f"could not save project checkpoint: {self._last_error}"
                    ) from self._last_exception
            return self._path

    def add_session(self, session: MeasurementSession) -> None:
        """Add a new emitter session and persist it immediately."""
        with self._lock:
            self._ensure_open()
            if not isinstance(session, MeasurementSession):
                raise TypeError("session must be a MeasurementSession")
            if any(item.speaker_id == session.speaker_id for item in self._project.sessions):
                raise ValueError("project already contains this speaker session")
            updated = A10DProject(
                name=self._project.name,
                workflow=self._project.workflow,
                sessions=self._project.sessions + (session,),
            )
            self._project = updated
            session.add_change_listener(self._listener)
            self._dirty = True
            self._write_checkpoint()

    def rename(self, name: str) -> None:
        """Rename the project and persist the updated manifest."""
        with self._lock:
            self._ensure_open()
            self._project = A10DProject(
                name=name,
                workflow=self._project.workflow,
                sessions=self._project.sessions,
            )
            self._dirty = True
            self._write_checkpoint()

    def close(self) -> Path:
        """Flush the final state, then detach callbacks."""
        with self._lock:
            path = self.flush()
            self._project.workflow.remove_change_listener(self._listener)
            for session in self._project.sessions:
                session.remove_change_listener(self._listener)
            self._closed = True
            return path
