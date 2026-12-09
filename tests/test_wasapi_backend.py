from types import SimpleNamespace

import numpy as np
import pytest

from awave_phasealign.audio_backend import AudioFormat
from awave_phasealign.wasapi_backend import (
    AudioBackendError,
    PortAudioWindowsBackend,
)


class CallbackAbort(Exception):
    pass


class CallbackStop(Exception):
    pass


class FakeStream:
    def __init__(self, **kwargs):
        self.callback = kwargs["callback"]
        self.kwargs = kwargs
        self.active = False
        self.closed = False

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.closed = True


class FakeSoundDevice:
    CallbackAbort = CallbackAbort
    CallbackStop = CallbackStop

    class WasapiSettings:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def __init__(self):
        self.hostapis = [
            {"name": "Windows WASAPI", "default_input_device": 0, "default_output_device": 1},
            {"name": "MME", "default_input_device": 2, "default_output_device": 2},
        ]
        self.devices = [
            {"name": "USB Measurement Mic", "hostapi": 0, "max_input_channels": 2,
             "max_output_channels": 0, "default_samplerate": 48_000.0},
            {"name": "Laptop Speakers", "hostapi": 0, "max_input_channels": 0,
             "max_output_channels": 2, "default_samplerate": 48_000.0},
            {"name": "Legacy USB Mic", "hostapi": 1, "max_input_channels": 1,
             "max_output_channels": 0, "default_samplerate": 44_100.0},
        ]
        self.checked = []
        self.last_input_stream = None
        self.last_output_stream = None

    def query_hostapis(self, index=None):
        if index is None:
            return self.hostapis
        return self.hostapis[index]

    def query_devices(self, device=None):
        if device is None:
            return self.devices
        return self.devices[device]

    def check_input_settings(self, **kwargs):
        self.checked.append(("input", kwargs))
        if kwargs["samplerate"] == 44_100 and kwargs["extra_settings"] is not None:
            if kwargs["extra_settings"].kwargs["exclusive"]:
                raise RuntimeError("exclusive 44.1k unsupported")

    def check_output_settings(self, **kwargs):
        self.checked.append(("output", kwargs))

    def InputStream(self, **kwargs):
        self.last_input_stream = FakeStream(**kwargs)
        return self.last_input_stream

    def OutputStream(self, **kwargs):
        self.last_output_stream = FakeStream(**kwargs)
        return self.last_output_stream


def _backend():
    fake = FakeSoundDevice()
    return PortAudioWindowsBackend(fake), fake


def test_enumerates_all_host_api_endpoints_without_model_whitelist():
    backend, _ = _backend()
    devices = backend.list_devices()
    assert [device.name for device in devices] == [
        "USB Measurement Mic", "Laptop Speakers", "Legacy USB Mic",
    ]
    assert devices[0].is_default_input
    assert devices[1].is_default_output
    assert devices[2].host_api == "MME"
    assert devices[0].transient_id != devices[2].transient_id


def test_probes_supported_input_rates_and_wasapi_shared_exclusive_modes():
    backend, fake = _backend()
    mic = backend.list_devices()[0]
    formats = backend.probe_input_formats(mic, sample_rates=(44_100, 48_000))
    assert AudioFormat(48_000, 1, "float32", False) in formats
    assert AudioFormat(48_000, 1, "float32", True) in formats
    assert AudioFormat(44_100, 1, "float32", False) in formats
    assert AudioFormat(44_100, 1, "float32", True) not in formats
    assert any(
        item[1]["extra_settings"].kwargs["auto_convert"] is False
        for item in fake.checked if item[1]["extra_settings"] is not None
    )


def test_capture_preserves_adc_timestamps_and_reports_overflow():
    backend, fake = _backend()
    mic = backend.list_devices()[0]
    session = backend.open_input(mic, AudioFormat(48_000, 1), queue_blocks=4)
    session.start()
    data = np.array([[0.1], [-0.2]], dtype=np.float32)
    time_info = SimpleNamespace(inputBufferAdcTime=12.5, currentTime=12.6)
    status = SimpleNamespace(input_overflow=True)
    fake.last_input_stream.callback(data, len(data), time_info, status)
    data[:] = 0.9
    block = session.read(timeout=0.1)
    assert block.adc_time_s == 12.5
    assert block.callback_time_s == 12.6
    assert np.array_equal(block.samples[:, 0], np.array([0.1, -0.2], dtype=np.float32))
    assert block.input_overflow
    assert session.diagnostics.callback_input_overflows == 1
    with pytest.raises(ValueError):
        block.samples.setflags(write=True)
    session.close()


def test_capture_queue_overflow_is_counted_instead_of_silently_hidden():
    backend, fake = _backend()
    mic = backend.list_devices()[0]
    session = backend.open_input(mic, AudioFormat(48_000, 1), queue_blocks=2)
    session.start()
    times = SimpleNamespace(inputBufferAdcTime=1.0, currentTime=1.1)
    for _ in range(3):
        fake.last_input_stream.callback(
            np.zeros((4, 1), dtype=np.float32), 4, times, SimpleNamespace(input_overflow=False)
        )
    assert session.diagnostics.dropped_blocks == 1
    session.close()


def test_playback_is_sample_exact_and_reports_dac_time_and_underflow():
    backend, fake = _backend()
    speaker = backend.list_devices()[1]
    samples = np.array([[0.1, -0.1], [0.2, -0.2], [0.3, -0.3]], dtype=np.float32)
    session = backend.open_output(speaker, AudioFormat(48_000, 2), samples)
    session.start()
    out = np.empty((2, 2), dtype=np.float32)
    fake.last_output_stream.callback(
        out, 2, SimpleNamespace(outputBufferDacTime=7.25), SimpleNamespace(output_underflow=True)
    )
    assert np.array_equal(out, samples[:2])
    out2 = np.empty((2, 2), dtype=np.float32)
    with pytest.raises(CallbackStop):
        fake.last_output_stream.callback(
            out2, 2, SimpleNamespace(outputBufferDacTime=7.30),
            SimpleNamespace(output_underflow=False),
        )
    assert np.array_equal(out2[0], samples[2])
    assert np.array_equal(out2[1], np.zeros(2, dtype=np.float32))
    assert session.diagnostics.output_underflows == 1
    assert session.diagnostics.first_output_dac_time_s == 7.25
    assert session.diagnostics.frames_submitted == 3
    assert session.diagnostics.total_frames == 3
    assert session.diagnostics.completed
    fake.last_output_stream.active = False
    session.wait(timeout=0.1)
    session.close()


def test_stale_device_index_is_rejected_after_endpoint_change():
    backend, fake = _backend()
    mic = backend.list_devices()[0]
    fake.devices[0]["name"] = "Different Endpoint"
    with pytest.raises(AudioBackendError, match="no longer available"):
        backend.open_input(mic, AudioFormat(48_000, 1))


def test_audio_format_rejects_invalid_channel_count_and_dtype():
    with pytest.raises(ValueError):
        AudioFormat(48_000, 3).validate(max_channels=2)
    with pytest.raises(ValueError):
        AudioFormat(48_000, 1, dtype="int8").validate(max_channels=2)
    AudioFormat(48_000, 1, dtype="int16").validate(max_channels=2)
    with pytest.raises(ValueError):
        AudioFormat(48_000, 1, dtype="int16").validate(
            max_channels=2, allow_integer=False,
        )



def test_playback_wait_rejects_early_stop_instead_of_reporting_success():
    backend, fake = _backend()
    speaker = backend.list_devices()[1]
    session = backend.open_output(
        speaker, AudioFormat(48_000, 2), np.ones((8, 2), dtype=np.float32) * 0.1
    )
    session.start()
    session.stop()
    with pytest.raises(AudioBackendError, match="before the complete signal"):
        session.wait(timeout=0.1)
    session.close()



def test_stale_device_descriptor_is_rejected_when_endpoint_capabilities_change():
    backend, fake = _backend()
    mic = backend.list_devices()[0]
    fake.devices[0]["max_input_channels"] = 1
    with pytest.raises(AudioBackendError, match="no longer available"):
        backend.open_input(mic, AudioFormat(48_000, 1))



def test_capture_callback_aborts_and_records_frame_count_mismatch():
    backend, fake = _backend()
    mic = backend.list_devices()[0]
    session = backend.open_input(mic, AudioFormat(48_000, 1))
    session.start()
    with pytest.raises(CallbackAbort):
        fake.last_input_stream.callback(
            np.zeros((2, 1), dtype=np.float32), 3,
            SimpleNamespace(inputBufferAdcTime=1.0, currentTime=1.1),
            SimpleNamespace(input_overflow=False),
        )
    assert session.diagnostics.callback_errors
    session.close()


def test_playback_callback_aborts_and_records_frame_count_mismatch():
    backend, fake = _backend()
    speaker = backend.list_devices()[1]
    session = backend.open_output(
        speaker, AudioFormat(48_000, 2), np.ones((4, 2), dtype=np.float32) * 0.1
    )
    session.start()
    with pytest.raises(CallbackAbort):
        fake.last_output_stream.callback(
            np.empty((2, 2), dtype=np.float32), 3,
            SimpleNamespace(outputBufferDacTime=1.0),
            SimpleNamespace(output_underflow=False),
        )
    assert session.diagnostics.callback_errors
    session.close()



def test_pcm16_input_is_normalized_to_float32_without_losing_sign_or_scale():
    backend, fake = _backend()
    mic = backend.list_devices()[0]
    formats = backend.probe_input_formats(mic, sample_rates=(48_000,))
    assert AudioFormat(48_000, 1, "int16", False) in formats
    session = backend.open_input(mic, AudioFormat(48_000, 1, "int16"))
    session.start()
    data = np.array([[16_384], [-32_768]], dtype=np.int16)
    fake.last_input_stream.callback(
        data, 2,
        SimpleNamespace(inputBufferAdcTime=3.0, currentTime=3.1),
        SimpleNamespace(input_overflow=False),
    )
    block = session.read(timeout=0.1)
    assert block.samples.dtype == np.float32
    assert np.allclose(block.samples[:, 0], np.array([0.5, -1.0], dtype=np.float32))
    session.close()


def test_pcm32_input_is_normalized_to_float32():
    backend, fake = _backend()
    mic = backend.list_devices()[0]
    session = backend.open_input(mic, AudioFormat(48_000, 1, "int32"))
    session.start()
    data = np.array([[1_073_741_824], [-2_147_483_648]], dtype=np.int32)
    fake.last_input_stream.callback(
        data, 2,
        SimpleNamespace(inputBufferAdcTime=4.0, currentTime=4.1),
        SimpleNamespace(input_overflow=False),
    )
    block = session.read(timeout=0.1)
    assert np.allclose(block.samples[:, 0], np.array([0.5, -1.0], dtype=np.float32))
    session.close()



def test_playback_rejects_nonfinite_first_dac_timestamp_instead_of_using_later_buffer():
    backend, fake = _backend()
    speaker = backend.list_devices()[1]
    session = backend.open_output(
        speaker, AudioFormat(48_000, 2), np.ones((8, 2), dtype=np.float32) * 0.1
    )
    session.start()
    out = np.empty((2, 2), dtype=np.float32)
    with pytest.raises(CallbackAbort):
        fake.last_output_stream.callback(
            out, 2, SimpleNamespace(outputBufferDacTime=float("nan")),
            SimpleNamespace(output_underflow=False),
        )
    assert session.diagnostics.first_output_dac_time_s is None
    assert session.diagnostics.callback_errors
    session.close()



def test_endpoint_identity_key_is_independent_of_portaudio_indexes():
    backend, fake = _backend()
    first = backend.list_devices()[0]
    fake.devices = [fake.devices[1], fake.devices[0], fake.devices[2]]
    second = backend.list_devices()[1]
    assert first.device_index != second.device_index
    assert first.identity_key == second.identity_key


def test_unique_endpoint_is_resolved_after_portaudio_reorders_devices():
    backend, fake = _backend()
    mic = backend.list_devices()[0]
    fake.devices = [fake.devices[1], fake.devices[2], fake.devices[0]]
    session = backend.open_input(mic, AudioFormat(48_000, 1))
    assert fake.last_input_stream.kwargs["device"] == 2
    session.close()


def test_resolve_refuses_to_guess_when_duplicate_endpoint_match_moves():
    backend, fake = _backend()
    mic = backend.list_devices()[0]
    duplicate = dict(fake.devices[0])
    # Move the original endpoint away from its old index and leave two
    # indistinguishable matches. The backend must not guess between them.
    fake.devices = [fake.devices[1], fake.devices[0], duplicate, fake.devices[2]]
    with pytest.raises(AudioBackendError, match="multiple indistinguishable"):
        backend.open_input(mic, AudioFormat(48_000, 1))
