import threading
from dataclasses import replace

import numpy as np
import pytest

from awave_phasealign.audio_backend import (
    AudioBlock, AudioDevice, AudioFormat, CaptureDiagnostics, PlaybackDiagnostics,
)
from awave_phasealign.capture_pipeline import CaptureCancelledError, CapturePipelineError
from awave_phasealign.level_probe_capture import (
    build_band_limited_level_probe, execute_level_probe_capture,
)

RATE = 48_000
MIC = AudioDevice(0, 0, "mic", "WASAPI", 1, 0, RATE, True, False)
OUT = AudioDevice(1, 0, "out", "WASAPI", 0, 2, RATE, False, True)


class FakeCapture:
    def __init__(self, *, gain, noise, clipped, gain_ramp_db, events, start_time):
        self.signal = np.zeros(1, dtype=np.float32)
        self.gain, self.noise, self.clipped = gain, noise, clipped
        self.gain_ramp_db = gain_ramp_db
        self.events, self.start_time = events, start_time
        self.cursor, self.block_size, self.started = 0, 512, False

    def start(self):
        self.started = True
        self.events.append("capture.start")

    def read(self, timeout=None):
        assert self.started
        count = self.block_size
        t0 = self.start_time + self.cursor / RATE
        times = t0 + np.arange(count) / RATE
        indices = np.rint((times - 100.0) * RATE).astype(int)
        data = np.zeros(count, dtype=np.float64)
        valid = (indices >= 0) & (indices < len(self.signal))
        if np.any(valid):
            position = indices[valid] / max(1, len(self.signal) - 1)
            ramp = 10.0 ** ((self.gain_ramp_db * (position - 0.5)) / 20.0)
            data[valid] = self.signal[indices[valid]] * self.gain * ramp
        rng = np.random.default_rng(self.cursor + 1)
        data += rng.normal(0.0, self.noise, count)
        if self.clipped:
            data[valid] = np.sign(data[valid]) * np.minimum(np.abs(data[valid]), 1.0)
        self.cursor += count
        return AudioBlock(
            data.astype(np.float32).reshape(-1, 1),
            adc_time_s=t0, callback_time_s=200.0 + self.cursor / RATE,
            input_overflow=False, status_text="",
        )

    def stop(self):
        self.events.append("capture.stop")

    def close(self):
        self.events.append("capture.close")

    @property
    def diagnostics(self):
        return CaptureDiagnostics(0, 0, ())


class FakePlayback:
    def __init__(self, frames, events, underflows):
        self.frames, self.events, self.underflows = frames, events, underflows

    def start(self):
        assert "capture.start" in self.events
        self.events.append("playback.start")

    def wait(self, timeout=None):
        self.events.append("playback.wait")

    def stop(self):
        self.events.append("playback.stop")

    def close(self):
        self.events.append("playback.close")

    @property
    def diagnostics(self):
        return PlaybackDiagnostics(self.underflows, 100.0, self.frames, self.frames, True, ())


class FakeBackend:
    def __init__(self, *, gain=0.5, noise=1e-5, clipped=False, underflows=0, capture_start=99.8, gain_ramp_db=0.0):
        self.events = []
        self.gain, self.noise, self.clipped = gain, noise, clipped
        self.underflows, self.capture_start = underflows, capture_start
        self.gain_ramp_db = gain_ramp_db

    def open_input(self, device, audio_format, *, queue_blocks=256):
        self.events.append("capture.open")
        self.capture = FakeCapture(
            gain=self.gain, noise=self.noise, clipped=self.clipped,
            gain_ramp_db=self.gain_ramp_db,
            events=self.events, start_time=self.capture_start,
        )
        return self.capture

    def open_output(self, device, audio_format, samples):
        self.events.append("playback.open")
        self.capture.signal = samples[:, 0]
        self.playback = FakePlayback(len(samples), self.events, self.underflows)
        return self.playback


def make_probe():
    return build_band_limited_level_probe(
        low_hz=400.0, high_hz=8_000.0, duration_s=0.6,
        target_peak_dbfs=-36.0, output_channel="left", seed=7,
    )


def execute(backend, probe=None, **kwargs):
    probe = probe or make_probe()
    return execute_level_probe_capture(
        backend, input_device=MIC, output_device=OUT,
        input_format=AudioFormat(RATE, 1), output_format=AudioFormat(RATE, 2),
        probe=probe, expected_level_dbfs=-36.0, input_channel=0, **kwargs,
    )


def test_generator_is_deterministic_band_limited_and_routes_one_channel():
    a, b = make_probe(), make_probe()
    assert np.array_equal(a.stereo, b.stereo)
    assert np.max(np.abs(a.stereo[:, 0])) == pytest.approx(10 ** (-36 / 20), rel=2e-5)
    assert np.max(np.abs(a.stereo[:, 1])) == 0
    assert np.all(a.stereo[:a.active_start_sample] == 0)
    assert np.all(a.stereo[a.active_end_sample:] == 0)


def test_executor_measures_level_and_snr_using_adc_dac_timestamps():
    backend = FakeBackend(gain=0.5, noise=1e-5)
    report = execute(backend)
    assert report.playback_level_dbfs == -36.0
    assert report.captured_peak_dbfs == pytest.approx(-42.02, abs=0.5)
    assert report.snr_db > 35
    assert report.stable
    assert backend.events.index("capture.start") < backend.events.index("playback.start")
    assert "capture.close" in backend.events and "playback.close" in backend.events


def test_executor_rejects_output_underflow_and_clipping():
    with pytest.raises(CapturePipelineError, match="integrity rejected"):
        execute(FakeBackend(underflows=1))
    with pytest.raises(CapturePipelineError, match="integrity rejected"):
        execute(FakeBackend(clipped=True, gain=1000.0, noise=0.0))


def test_executor_detects_level_drift_inside_the_active_probe():
    report = execute(FakeBackend(gain_ramp_db=6.0))
    assert not report.stable


def test_executor_rejects_malformed_probe_sample_rate():
    probe = make_probe()
    malformed = replace(probe, sample_rate=44_100)
    with pytest.raises(ValueError, match="48000 Hz sample rate"):
        execute(FakeBackend(), malformed)


def test_executor_rejects_capture_that_started_too_late_for_noise_window():
    with pytest.raises(CapturePipelineError, match="began after"):
        execute(FakeBackend(capture_start=100.1))


def test_cancellation_closes_streams_before_opening_them():
    backend = FakeBackend()
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CaptureCancelledError):
        execute(backend, cancel_event=cancel)
    assert "capture.open" not in backend.events
