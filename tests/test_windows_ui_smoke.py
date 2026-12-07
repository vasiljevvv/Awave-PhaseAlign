"""Windows Qt smoke test for the actual desktop widget tree."""
from __future__ import annotations

import os

import pytest


def test_desktop_window_builds_with_real_pyside_widgets_without_audio_hardware():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication
    from awave_phasealign.ui.main_window import MainWindow

    class EmptyBackend:
        def list_devices(self):
            return ()

    app = QApplication.instance() or QApplication([])
    window = MainWindow(backend=EmptyBackend())
    try:
        assert window.windowTitle() == "Awave PhaseAlign"
        assert window.project_create_button.text() == "Новый проект"
        assert window.project_open_button.text() == "Открыть .awaveproj"
        assert window.stage_actions is not None
        assert not window.capture_button.isEnabled()
        assert "Проект не открыт" in window.stage_title.text()
        app.processEvents()
    finally:
        window.close()
        app.processEvents()



def test_capture_task_forwards_the_active_session_logger(monkeypatch):
    pytest.importorskip("PySide6")
    from types import SimpleNamespace

    from awave_phasealign.ui import main_window

    logger = object()
    captured = {}
    result = object()

    def fake_execute_protocol_capture(backend, **kwargs):
        captured.update(kwargs)
        return result

    monkeypatch.setattr(
        main_window, "execute_protocol_capture", fake_execute_protocol_capture
    )
    session = SimpleNamespace(context_fingerprint="capture-context")
    microphone_calibration = object()
    task = main_window._CaptureTask(
        object(), object(), object(), object(), object(), object(),
        session, 0, session_logger=logger,
        microphone_calibration=microphone_calibration,
    )
    task.run()

    assert captured["session_logger"] is logger
    assert captured["microphone_calibration"] is microphone_calibration
    assert captured["context_fingerprint"] == "capture-context"
