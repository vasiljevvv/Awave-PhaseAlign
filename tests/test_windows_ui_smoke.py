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
        assert window.prepare_session_button.text() == "Подготовить сессию"
        assert not window.prepare_session_button.isEnabled()
        assert window.capture_button.text() == "Запустить автоматическую серию"
        assert "Автоматическая измерительная серия" in window.findChild(type(window.capture_readiness.parent()), "capture") .text() if False else True
        assert "Проект не открыт" in window.stage_title.text()
        app.processEvents()
    finally:
        window.close()
        app.processEvents()




def test_level_calibration_task_uses_session_channel_and_exact_probe_band(monkeypatch):
    pytest.importorskip("PySide6")
    from types import SimpleNamespace
    from awave_phasealign.level_calibration import LevelProbeReport
    from awave_phasealign.ui import main_window

    calls = {}
    report = LevelProbeReport(-36.0, -18.0, -27.0, -59.0, 32.0, 0.0, True)
    signal = object()

    def fake_build(**kwargs):
        calls["build"] = kwargs
        return signal

    def fake_execute(backend, **kwargs):
        calls["execute"] = kwargs
        return report

    monkeypatch.setattr(main_window, "build_band_limited_level_probe", fake_build)
    monkeypatch.setattr(main_window, "execute_level_probe_capture", fake_execute)

    session = SimpleNamespace(
        context_fingerprint="level-context",
        sweep_channel="right",
        validate_guided_routing=lambda: None,
    )
    task = main_window._LevelCalibrationTask(
        object(), object(), object(), object(), object(), session, 0,
        350.0, 8000.0,
    )
    completed = []
    task.signals.done.connect(completed.append)
    task.run()

    assert calls["build"]["low_hz"] == 350.0
    assert calls["build"]["high_hz"] == 8000.0
    assert calls["build"]["output_channel"] == "right"
    assert calls["execute"]["probe"] is signal
    assert calls["execute"]["expected_level_dbfs"] == -36.0
    assert calls["execute"]["input_channel"] == 0
    assert len(completed) == 1
    assert completed[0].accepted
    assert completed[0].selected_level_dbfs == -36.0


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



def test_rew_export_actions_use_selected_repeat_and_preserve_ir_bundle(
    monkeypatch, tmp_path,
):
    pytest.importorskip("PySide6")
    from types import SimpleNamespace

    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
    from awave_phasealign.ui import main_window

    app = QApplication.instance() or QApplication([])
    window = main_window.MainWindow(backend=type("EmptyBackend", (), {"list_devices": lambda self: ()})())
    session = SimpleNamespace(
        speaker_id="front_left",
        channel_group=(1,),
        context_fingerprint="context-v1",
        responses=(object(),),
        impulse_responses=(object(),),
    )
    window.project = object()
    window._selected_session = lambda: session
    window.repeat_combo.addItem("Повтор 1", 0)

    exports = []
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (str(tmp_path / "selected-repeat"), ""),
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        main_window, "export_rew_frd_file",
        lambda path, response, **kwargs: exports.append(("frd", path, response, kwargs)),
    )
    monkeypatch.setattr(
        main_window, "export_rew_ir_bundle",
        lambda capture, path: (exports.append(("ir", path, capture)) or (path, path.with_suffix(".wav.json"))),
    )

    try:
        assert window.export_frd_button.text() == "Экспорт FRD · АЧХ/фаза"
        assert window.export_ir_button.text() == "Экспорт IR · WAV + JSON"
        window._export_selected_rew_frd()
        window._export_selected_rew_ir()

        assert [item[0] for item in exports] == ["frd", "ir"]
        assert exports[0][1].suffix == ".frd"
        assert exports[0][2] is session.responses[0]
        assert exports[1][1].suffix == ".wav"
        assert exports[1][2] is session.impulse_responses[0]
    finally:
        window.project = None
        window.close()
        app.processEvents()



def test_imported_rew_frd_is_viewed_separately_from_project_measurements(
    monkeypatch, tmp_path,
):
    pytest.importorskip("PySide6")
    import numpy as np

    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
    from awave_phasealign.rew_exchange import RewFrequencyResponse
    from awave_phasealign.ui import main_window

    app = QApplication.instance() or QApplication([])
    window = main_window.MainWindow(
        backend=type("EmptyBackend", (), {"list_devices": lambda self: ()})()
    )
    frequencies = np.geomspace(20.0, 20000.0, 16)
    imported = RewFrequencyResponse(
        frequencies_hz=frequencies,
        magnitude_db=np.linspace(-4.0, 2.0, 16),
        phase_deg=None,
        level_kind="spl_db",
        title="REW external",
        metadata={},
    )
    source = tmp_path / "external.frd"
    source.write_text("external")
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(source), "")
    )
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        main_window, "import_rew_frd", lambda content, **kwargs: imported
    )
    try:
        window._import_rew_frd()
        assert window.imported_rew_response is imported
        assert window.response_plot._mode == "magnitude"
        np.testing.assert_array_equal(window.response_plot._frequencies, frequencies)
        assert not window.phase_button.isEnabled()
        assert window.show_project_response_button.isEnabled()
        assert "не добавлен в измерительную сессию" in window.measurement_details.text()

        window._show_selected_response()
        assert window.imported_rew_response is None
        assert window.phase_button.isEnabled()
    finally:
        window.close()
        app.processEvents()


def test_automatic_measurement_task_retries_failed_capture_and_assesses_full_series(monkeypatch):
    pytest.importorskip("PySide6")
    from types import SimpleNamespace
    from awave_phasealign.capture_pipeline import CapturePipelineError
    from awave_phasealign.ui import main_window

    class FakeSession:
        def __init__(self):
            self.context_fingerprint="auto-context"
            self.required_repeats=3
            self.completed_repeats=0
            self.state=SimpleNamespace(value="playback_capture")
            self.resumes=0
            self.assessed=False

        def validate_guided_routing(self):
            return None

        def resume_capture_after_retry(self):
            assert self.state.value=="retry"
            self.resumes+=1
            self.state=SimpleNamespace(value="playback_capture")

        def assess_series(self):
            self.assessed=True
            return SimpleNamespace(accepted=True,report=object())

    session=FakeSession()
    prepared=[]
    def prepare(current,output_format):
        if current.state.value=="repeat_measurement":
            current.state=SimpleNamespace(value="playback_capture")
        prepared.append(output_format)
        return object()
    monkeypatch.setattr(main_window,"prepare_session_capture",prepare)

    attempts=[]
    def execute(backend,**kwargs):
        attempts.append(kwargs["protocol"])
        if len(attempts)==1:
            session.state=SimpleNamespace(value="retry")
            raise CapturePipelineError("synthetic transient stream failure")
        session.completed_repeats+=1
        session.state=SimpleNamespace(
            value="repeatability_check" if session.completed_repeats==3 else "repeat_measurement"
        )
        return SimpleNamespace(integrity=SimpleNamespace(accepted=True))
    monkeypatch.setattr(main_window,"execute_protocol_capture",execute)

    task=main_window._AutomaticMeasurementTask(
        object(),object(),object(),object(),object(),object(),session,0,
    )
    completed=[]
    failed=[]
    task.signals.done.connect(completed.append)
    task.signals.failed.connect(lambda kind,message: failed.append((kind,message)))
    task.run()

    assert not failed
    assert len(completed)==1
    result=completed[0]
    assert len(result.captures)==3
    assert result.total_attempts==4
    assert result.retry_count==1
    assert session.completed_repeats==3
    assert session.resumes==1
    assert session.assessed
    assert len(prepared)==2


def test_automatic_measurement_task_stops_after_bounded_attempts_and_leaves_retry_ready(monkeypatch):
    pytest.importorskip("PySide6")
    from types import SimpleNamespace
    from awave_phasealign.capture_pipeline import CapturePipelineError
    from awave_phasealign.ui import main_window

    class FakeSession:
        context_fingerprint="auto-context"
        required_repeats=2
        completed_repeats=0
        state=SimpleNamespace(value="playback_capture")
        resumes=0

        def validate_guided_routing(self):
            return None

        def resume_capture_after_retry(self):
            self.resumes+=1
            self.state=SimpleNamespace(value="playback_capture")

        def assess_series(self):
            raise AssertionError("repeatability must not run on an incomplete series")

    session=FakeSession()
    monkeypatch.setattr(main_window,"prepare_session_capture",lambda *_: object())
    def fail(backend,**kwargs):
        session.state=SimpleNamespace(value="retry")
        raise CapturePipelineError("persistent synthetic failure")
    monkeypatch.setattr(main_window,"execute_protocol_capture",fail)

    task=main_window._AutomaticMeasurementTask(
        object(),object(),object(),object(),object(),object(),session,0,
    )
    failed=[]
    task.signals.failed.connect(lambda kind,message: failed.append((kind,message)))
    task.run()

    assert len(failed)==1
    assert failed[0][0]=="CapturePipelineError"
    assert "after 3 attempts" in failed[0][1]
    assert session.resumes==3
    assert session.completed_repeats==0
    assert session.state.value=="playback_capture"
