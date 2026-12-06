"""UI-independent lifecycle controller for user-selected session logs.

A desktop GUI supplies a directory chooser callback (for example, a native
Windows folder dialog). This module owns cancellation, start/stop state and
application-level diagnostic events without depending on a GUI toolkit.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable
import os

from .session_logging import SessionLogger


DirectoryChoice = str | os.PathLike[str] | None
DirectoryChooser = Callable[[], DirectoryChoice]


class SessionLogController:
    """Own one session logger and delegate folder selection to the GUI."""

    def __init__(self) -> None:
        self._logger: SessionLogger | None = None
        self._last_error: str | None = None
        self._selection_cancelled = False
        self._stopped = False
        self._last_log_path: Path | None = None

    @property
    def active(self) -> bool:
        return self._logger is not None

    @property
    def log_path(self) -> Path | None:
        return self._logger.path if self._logger is not None else self._last_log_path

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def selection_cancelled(self) -> bool:
        return self._selection_cancelled

    @property
    def status(self) -> str:
        if self._logger is not None:
            return "recording"
        if self._last_error is not None:
            return "error"
        if self._selection_cancelled:
            return "cancelled"
        if self._stopped:
            return "stopped"
        return "not_started"

    def start_with_chooser(self, choose_directory: DirectoryChooser) -> SessionLogger | None:
        """Ask the UI for a directory; None means the user cancelled the dialog."""
        if self._logger is not None:
            raise RuntimeError("session logging is already active")
        if not callable(choose_directory):
            raise TypeError("choose_directory must be a callable directory chooser")
        self._last_error = None
        self._selection_cancelled = False
        self._stopped = False
        selected = choose_directory()
        if selected is None or (isinstance(selected, str) and not selected.strip()):
            self._selection_cancelled = True
            return None
        try:
            logger = SessionLogger.start(selected)
        except (OSError, TypeError, ValueError) as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise
        self._logger = logger
        self._last_log_path = logger.path
        logger.event("session_log_controller_started", selected_directory=str(Path(selected).expanduser()))
        return logger

    def start_in_directory(self, directory: DirectoryChoice) -> SessionLogger:
        """Start directly when a UI has already obtained explicit user consent."""
        if self._logger is not None:
            raise RuntimeError("session logging is already active")
        if directory is None or (isinstance(directory, str) and not directory.strip()):
            raise ValueError("a user-selected log directory is required")
        self._last_error = None
        self._selection_cancelled = False
        self._stopped = False
        try:
            logger = SessionLogger.start(directory)
        except (OSError, TypeError, ValueError) as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise
        self._logger = logger
        self._last_log_path = logger.path
        logger.event("session_log_controller_started", selected_directory=str(Path(directory).expanduser()))
        return logger

    def event(self, event: str, **details) -> None:
        """Forward an application event; reject silent operation without logging."""
        if self._logger is None:
            raise RuntimeError("session logging is not active")
        self._logger.event(event, **details)

    def stop(self, *, status: str = "completed") -> Path | None:
        """Close the current log and return its path for a GUI 'open folder' action."""
        if self._logger is None:
            return None
        logger = self._logger
        path = logger.path
        try:
            logger.close(status=status)
        except OSError as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._logger = None
            self._stopped = True
            self._stopped = True
        return path

    def handle_unhandled_exception(self, error: BaseException) -> None:
        """Record a top-level application exception and close the session as failed."""
        if self._logger is None:
            return
        logger = self._logger
        try:
            logger.exception("unhandled_application_exception", error)
            logger.close(status="failed")
        finally:
            self._logger = None
