"""Qt tests for endpoint selection persistence and safe refresh behavior."""
from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from awave_phasealign.audio_backend import AudioDevice
from awave_phasealign.microphone_calibration import load_builtin_em01_calibration
from awave_phasealign.ui.main_window import MainWindow


def _device(index, name, host, *, default=False):
    return AudioDevice(
        device_index=index,
        host_api_index=0 if host == "Windows WASAPI" else 1,
        name=name,
        host_api=host,
        max_input_channels=2,
        max_output_channels=0,
        default_sample_rate=48_000.0,
        is_default_input=default,
        is_default_output=False,
    )


class MutableBackend:
    def __init__(self, devices):
        self.devices = tuple(devices)

    def list_devices(self):
        return self.devices


def _app():
    return QApplication.instance() or QApplication([])


def test_refresh_preserves_selected_endpoint_when_portaudio_indexes_change():
    app = _app()
    first = _device(0, "EM-01", "Windows WASAPI", default=True)
    second = _device(1, "USB Mic", "MME")
    backend = MutableBackend((first, second))
    window = MainWindow(backend=backend)
    try:
        window.input_combo.setCurrentIndex(1)
        selected_key = window._selected_device("input").identity_key
        backend.devices = (
            _device(0, "USB Mic", "MME"),
            _device(1, "EM-01", "Windows WASAPI", default=True),
        )
        window.refresh_devices(False)
        assert window._selected_device("input").identity_key == selected_key
        assert window._selected_device("input").device_index == 0
    finally:
        window.close()
        app.processEvents()


def test_refresh_does_not_silently_replace_a_missing_selected_microphone():
    app = _app()
    first = _device(0, "EM-01", "Windows WASAPI", default=True)
    second = _device(1, "USB Mic", "MME")
    backend = MutableBackend((first, second))
    window = MainWindow(backend=backend)
    try:
        window.input_combo.setCurrentIndex(1)
        backend.devices = (_device(0, "EM-01", "Windows WASAPI", default=True),)
        window.refresh_devices(False)
        assert window.input_combo.currentIndex() == -1
        assert "больше не найдено" in window.input_info.text()
    finally:
        window.close()
        app.processEvents()


def test_duplicate_display_names_include_host_api_and_capabilities():
    app = _app()
    wasapi = _device(0, "USB Mic", "Windows WASAPI", default=True)
    mme = _device(1, "USB Mic", "MME")
    backend = MutableBackend((wasapi, mme))
    window = MainWindow(backend=backend)
    try:
        labels = [window.input_combo.itemText(i) for i in range(window.input_combo.count())]
        assert any("Windows WASAPI" in label for label in labels)
        assert any("MME" in label for label in labels)
        assert all("IN 2ch / OUT 0ch" in label for label in labels)
    finally:
        window.close()
        app.processEvents()



def test_em01_calibration_manager_requires_explicit_orientation_and_loads_exact_curve():
    app = _app()
    window = MainWindow(backend=MutableBackend(()))
    try:
        assert window.mic_orientation_combo.currentData() is None
        assert window.microphone_calibration is None
        window.mic_orientation_combo.setCurrentIndex(1)
        window._load_builtin_microphone_calibration()
        calibration = window.microphone_calibration
        assert calibration is not None
        assert calibration.orientation_deg == 0
        assert calibration.source_sha256 == "9bc540cb72eb7d73aee89ba1285f052ae199c4d429c16db520860af28cabb0b1"
        assert "500" in window.mic_calibration_info.text()
        assert "20.77–20000.73 Hz" in window.mic_calibration_info.text()
        window.mic_orientation_combo.setCurrentIndex(2)
        assert window.microphone_calibration is None
        assert "сброшена" in window.mic_calibration_info.text()
    finally:
        window.close()
        app.processEvents()


def test_session_capture_requires_exact_microphone_calibration_fingerprint():
    from types import SimpleNamespace
    app = _app()
    window = MainWindow(backend=MutableBackend(()))
    calibration = load_builtin_em01_calibration(orientation_deg=0)
    session = SimpleNamespace(
        microphone_calibration_fingerprint=calibration.fingerprint,
        microphone_calibration_provenance={
            "orientation_deg": 0,
            "source_sha256": calibration.source_sha256,
        },
    )
    try:
        with pytest.raises(RuntimeError, match="Загрузите тот же файл"):
            window._microphone_calibration_for_session(session)
        window.mic_orientation_combo.setCurrentIndex(1)
        window._set_microphone_calibration(calibration)
        assert window._microphone_calibration_for_session(session) is calibration
        window.mic_orientation_combo.setCurrentIndex(2)
        with pytest.raises(RuntimeError, match="Загрузите тот же файл"):
            window._microphone_calibration_for_session(session)
    finally:
        window.close()
        app.processEvents()
