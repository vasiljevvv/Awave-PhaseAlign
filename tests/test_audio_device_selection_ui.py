"""Qt tests for endpoint selection persistence and safe refresh behavior."""
from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from awave_phasealign.audio_backend import AudioDevice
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
