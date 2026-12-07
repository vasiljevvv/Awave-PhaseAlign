"""UI-independent lifecycle controller for user-selected session logs."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from .session_logging import SessionLogger

DirectoryChoice = str | os.PathLike[str] | None
DirectoryChooser = Callable[[], DirectoryChoice]


class SessionLogController:
    """Own one logger while leaving native folder-dialog implementation to the GUI."""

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
    def logger(self) -> SessionLogger | None:
        """Return the active logger for operations running under this controller."""
        return self._logger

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

    def _start(self, directory: DirectoryChoice) -> SessionLogger:
        if directory is None or (isinstance(directory, str) and not directory.strip()):
            raise ValueError("a user-selected log directory is required")
        try:
            logger = SessionLogger.start(directory)
        except (OSError, TypeError, ValueError) as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise
        self._logger = logger
        self._last_log_path = logger.path
        try:
            logger.event("session_log_controller_started",
                         selected_directory=str(Path(directory).expanduser()))
        except BaseException as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._logger = None
            try:
                logger.close(status="logging_error")
            except OSError:
                pass
            self._stopped = True
            raise
        return logger

    def start_with_chooser(self, choose_directory: DirectoryChooser) -> SessionLogger | None:
        """Invoke a GUI-supplied folder picker; None means the user cancelled."""
        if self._logger is not None:
            raise RuntimeError("session logging is already active")
        if not callable(choose_directory):
            raise TypeError("choose_directory must be a callable directory chooser")
        self._last_error = None
        self._selection_cancelled = False
        self._stopped = False
        try:
            selected = choose_directory()
        except BaseException as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise
        if selected is None or (isinstance(selected, str) and not selected.strip()):
            self._selection_cancelled = True
            return None
        return self._start(selected)

    def start_in_directory(self, directory: DirectoryChoice) -> SessionLogger:
        """Start after the GUI has already obtained explicit user consent."""
        if self._logger is not None:
            raise RuntimeError("session logging is already active")
        self._last_error = None
        self._selection_cancelled = False
        self._stopped = False
        return self._start(directory)

    def event(self, event: str, **details) -> None:
        if self._logger is None:
            raise RuntimeError("session logging is not active")
        self._logger.event(event, **details)

    def stop(self, *, status: str = "completed") -> Path | None:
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
        return path

    def handle_unhandled_exception(self, error: BaseException) -> None:
        """Persist the top-level traceback and close the session as failed."""
        if self._logger is None:
            return
        logger = self._logger
        try:
            try:
                logger.exception("unhandled_application_exception", error)
            finally:
                logger.close(status="failed")
        finally:
            self._logger = None
            self._stopped = True
