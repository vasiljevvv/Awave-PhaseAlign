"""User-selected, append-only JSONL diagnostics for one application session.

The logger records structured lifecycle metadata and exceptions. It never records
audio samples, calibration file contents, raw FRFs, or arbitrary object reprs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import threading
import traceback
import uuid
from typing import Any


LOG_SCHEMA_VERSION = 1


class SessionLogger:
    """Thread-safe JSON Lines session log stored in a user-selected directory."""

    def __init__(self, path: Path, *, session_id: str) -> None:
        self.path = path
        self.session_id = session_id
        self._lock = threading.RLock()
        self._closed = False
        self._sequence = 0
        self._stream = path.open("x", encoding="utf-8", newline="\n")
        try:
            self.event("session_started", app="Awave PhaseAlign",
                       python=platform.python_version(), platform=platform.platform())
        except BaseException:
            self._stream.close()
            self._closed = True
            raise

    @classmethod
    def start(cls, directory: str | os.PathLike[str]) -> "SessionLogger":
        """Create a new log in an existing directory explicitly chosen by the user."""
        if not isinstance(directory, (str, os.PathLike)):
            raise TypeError("log directory must be a filesystem path")
        root = Path(directory).expanduser()
        if not root.exists() or not root.is_dir():
            raise ValueError("selected log directory must already exist and be a directory")
        if not os.access(root, os.W_OK):
            raise PermissionError("selected log directory is not writable")
        session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
        path = root / f"awave-phasealign-{session_id}.jsonl"
        return cls(path, session_id=session_id)

    @staticmethod
    def _safe(value: Any) -> Any:
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            if value != value or value in (float("inf"), float("-inf")):
                return str(value)
            return value
        if isinstance(value, (list, tuple)):
            return [SessionLogger._safe(item) for item in value]
        if isinstance(value, dict):
            return {str(key): SessionLogger._safe(item) for key, item in value.items()
                    if isinstance(key, (str, int))}
        return f"<{type(value).__name__}>"

    def event(self, event: str, **details: Any) -> None:
        """Append one structured event and flush it immediately to disk."""
        if not isinstance(event, str) or not event.strip():
            raise ValueError("event name must be a non-empty string")
        with self._lock:
            if self._closed:
                raise RuntimeError("session logger is closed")
            self._sequence += 1
            record = {
                "schema_version": LOG_SCHEMA_VERSION,
                "sequence": self._sequence,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "session_id": self.session_id,
                "event": event,
                "details": self._safe(details),
            }
            encoded = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            self._stream.write(encoded + "\n")
            self._stream.flush()
            os.fsync(self._stream.fileno())

    def exception(self, event: str, error: BaseException, **details: Any) -> None:
        """Record exception type, message and traceback without serializing app objects."""
        self.event(event, **details, exception_type=type(error).__name__,
                   exception_message=str(error),
                   traceback="".join(traceback.format_exception(type(error), error, error.__traceback__)))

    def close(self, *, status: str = "closed") -> None:
        with self._lock:
            if self._closed:
                return
            try:
                self.event("session_ended", status=status)
            finally:
                # Close the file even when the final fsync/write fails (e.g. disk full).
                self._stream.close()
                self._closed = True

    def __enter__(self) -> "SessionLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            try:
                self.exception("unhandled_session_exception", exc)
            finally:
                self.close(status="failed")
        else:
            self.close(status="completed")
        return False


def logged_operation(name: str):
    """Decorator for public operations accepting a session_logger keyword."""
    from functools import wraps

    if not isinstance(name, str) or not name.strip():
        raise ValueError("operation name must be non-empty")

    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            logger = kwargs.get("session_logger")
            if logger is not None:
                logger.event("operation_started", operation=name)
            try:
                result = function(*args, **kwargs)
            except BaseException as exc:
                if logger is not None:
                    logger.exception("operation_failed", exc, operation=name)
                raise
            if logger is not None:
                logger.event("operation_completed", operation=name)
            return result
        return wrapped
    return decorate
