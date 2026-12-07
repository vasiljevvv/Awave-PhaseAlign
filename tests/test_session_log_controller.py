import json

import pytest

from awave_phasealign.session_log_controller import SessionLogController


def test_controller_uses_directory_selected_by_user_and_stops(tmp_path):
    controller = SessionLogController()
    chosen = []
    logger = controller.start_with_chooser(lambda: chosen.append(tmp_path) or tmp_path)
    assert logger is not None
    assert controller.active
    assert controller.status == "recording"
    assert controller.logger is logger
    assert controller.log_path.parent == tmp_path
    controller.event("ui_action", action="start_measurement")
    path = controller.stop()
    assert path == logger.path
    assert not controller.active
    assert controller.logger is None
    assert controller.status == "stopped"
    assert controller.log_path == path
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert records[1]["event"] == "session_log_controller_started"
    assert records[2]["event"] == "ui_action"
    assert records[-1]["details"]["status"] == "completed"


def test_controller_treats_cancelled_folder_dialog_as_no_session(tmp_path):
    controller = SessionLogController()
    assert controller.start_with_chooser(lambda: None) is None
    assert controller.selection_cancelled
    assert controller.status == "cancelled"
    assert not list(tmp_path.iterdir())


def test_controller_rejects_missing_or_invalid_user_selection(tmp_path):
    controller = SessionLogController()
    with pytest.raises(ValueError, match="required"):
        controller.start_in_directory(None)
    assert controller.status == "not_started"
    with pytest.raises(ValueError, match="already exist"):
        controller.start_with_chooser(lambda: tmp_path / "not-created")
    assert controller.status == "error"
    assert controller.last_error is not None


def test_controller_prevents_two_active_session_logs(tmp_path):
    controller = SessionLogController()
    controller.start_in_directory(tmp_path)
    with pytest.raises(RuntimeError, match="already active"):
        controller.start_in_directory(tmp_path)
    controller.stop()


def test_controller_records_top_level_exception_and_closes_failed_session(tmp_path):
    controller = SessionLogController()
    logger = controller.start_in_directory(tmp_path)
    try:
        raise RuntimeError("application crash simulation")
    except RuntimeError as exc:
        controller.handle_unhandled_exception(exc)
    assert not controller.active
    records = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    assert records[-2]["event"] == "unhandled_application_exception"
    assert records[-1]["details"]["status"] == "failed"


def test_controller_closes_log_if_top_level_exception_recording_fails(tmp_path, monkeypatch):
    controller = SessionLogController()
    logger = controller.start_in_directory(tmp_path)
    stream = logger._stream

    def fail_exception(*args, **kwargs):
        raise OSError("diagnostic write failed")

    monkeypatch.setattr(logger, "exception", fail_exception)
    with pytest.raises(OSError, match="diagnostic write failed"):
        controller.handle_unhandled_exception(RuntimeError("app failure"))
    assert not controller.active
    assert stream.closed
    assert controller.status == "stopped"


def test_controller_exposes_folder_picker_exception_as_error(tmp_path):
    controller = SessionLogController()

    def broken_picker():
        raise OSError("folder dialog unavailable")

    with pytest.raises(OSError, match="folder dialog unavailable"):
        controller.start_with_chooser(broken_picker)
    assert controller.status == "error"
    assert "folder dialog unavailable" in controller.last_error
    assert not list(tmp_path.iterdir())
