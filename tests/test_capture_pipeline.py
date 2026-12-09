"""Tests for capture orchestration, native-rate frame counts, and fail-closed behavior."""

from dataclasses import replace

import numpy as np
import pytest

from awave_phasealign.audio_backend import (
    AudioBlock, AudioDevice, AudioFormat, CaptureDiagnostics, PlaybackDiagnostics,
)
from awave_phasealign.capture_pipeline import CapturePipelineError, execute_protocol_capture
from awave_phasealign.quality import FrequencyBandSnr, FrequencyDependentSnrReport, SweepSnrReport
from awave_phasealign.signal_protocol import (
    CaptureAnalysis, ClockEstimate, ComplexFrequencyResponse, MarkerDetection, QualityReport,
)
from awave_phasealign.level_calibration import LevelCalibrationResult, LevelProbeReport
from awave_phasealign.session import MeasurementSession
from awave_phasealign.summation_context import SummationMeasurementContext
from awave_phasealign.signal_protocol import ProtocolConfig, build_protocol
from awave_phasealign.workflow import MeasurementState


class FakeCapture:
    def __init__(self, *, sample_rate, channels, total_frames, events, signal_value=0.0):
        self.sample_rate = sample_rate
        self.channels = channels
        self.remaining = total_frames
        self.cursor = 0
        self.events = events
        self.signal_value = signal_value

    def start(self):
        self.events.append("capture.start")

    def read(self, timeout=None):
        count = min(1024, self.remaining)
        if count <= 0:
            raise TimeoutError("no more frames")
        self.remaining -= count
        block = AudioBlock(
            np.full((count, self.channels), self.signal_value, dtype=np.float32),
            adc_time_s=self.cursor / self.sample_rate,
            callback_time_s=10.0 + self.cursor / self.sample_rate,
            input_overflow=False,
            status_text="",
        )
        self.cursor += count
        return block

    def stop(self):
        self.events.append("capture.stop")

    def close(self):
        self.events.append("capture.close")

    @property
    def diagnostics(self):
        return CaptureDiagnostics(0, 0, ())


class FakePlayback:
    def __init__(self, frames, events, *, underflows=0):
        self.frames = frames
        self.events = events
        self.underflows = underflows

    def start(self):
        self.events.append("playback.start")

    def wait(self, timeout=None):
        self.events.append("playback.wait")

    def stop(self):
        self.events.append("playback.stop")

    def close(self):
        self.events.append("playback.close")

    @property
    def diagnostics(self):
        return PlaybackDiagnostics(
            self.underflows, 1.0, self.frames, self.frames, True, (),
        )


class FakeBackend:
    def __init__(self, *, capture_rate, channels=1, underflows=0, signal_value=0.0):
        self.events = []
        self.capture_rate = capture_rate
        self.channels = channels
        self.underflows = underflows
        self.signal_value = signal_value
        self.capture = None
        self.playback = None

    def open_input(self, device, audio_format, *, queue_blocks=256):
        self.events.append("capture.open")
        total = round(
            self.protocol.stereo.shape[0] * self.capture_rate / self.protocol.sample_rate
            + 0.150 * self.capture_rate
        )
        self.capture = FakeCapture(
            sample_rate=self.capture_rate, channels=self.channels,
            total_frames=total, events=self.events, signal_value=self.signal_value,
        )
        return self.capture

    def open_output(self, device, audio_format, samples):
        self.events.append("playback.open")
        self.playback = FakePlayback(
            len(samples), self.events, underflows=self.underflows,
        )
        return self.playback


def make_ready_session(summation_context=None):
    session = MeasurementSession(
        "front_left", context_fingerprint="ctx", summation_context=summation_context,
        sweep_channel="left" if summation_context is not None else None,
        routing_fingerprint="confirmed-left-route" if summation_context is not None else None,
    )
    session.routing_prepared()
    session.confirm_routing()
    session.level_calibration_finished(LevelCalibrationResult(
        accepted=True,
        selected_level_dbfs=-36.0,
        reports=(LevelProbeReport(
            playback_level_dbfs=-36.0,
            captured_peak_dbfs=-18.0,
            signal_rms_dbfs=-24.0,
            noise_rms_dbfs=-60.0,
            snr_db=36.0,
            clipping_fraction=0.0,
            stable=True,
        ),),
        reasons=(),
        context_fingerprint="ctx",
    ))
    return session


def make_protocol(sweep_channel="left"):
    return build_protocol(ProtocolConfig(
        sample_rate=16_000,
        pre_roll_s=0.05,
        marker_duration_s=0.025,
        marker_gap_s=0.05,
        marker_post_gap_s=0.75,
        sweep_duration_s=0.20,
        sweep_start_hz=100.0,
        sweep_end_hz=7_000.0,
        marker_start_hz=3_000.0,
        marker_end_hz=3_500.0,
        sweep_level=10 ** (-36.0 / 20.0),
    ), sweep_channel=sweep_channel)


def test_pipeline_starts_capture_before_playback_and_scales_native_capture_frames():
    protocol = make_protocol()
    backend = FakeBackend(capture_rate=48_000)
    backend.protocol = protocol
    session = make_ready_session()
    # The first capture is already enabled after calibration.
    with pytest.raises(CapturePipelineError, match="integrity checks rejected"):
        execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 48_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(48_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
        )
    assert backend.events.index("capture.open") < backend.events.index("playback.open")
    assert backend.events.index("playback.open") < backend.events.index("capture.start")
    assert backend.events.index("capture.start") < backend.events.index("playback.start")
    assert backend.capture.cursor == round(len(protocol.stereo) * 3 + 0.150 * 48_000)
    assert session.state is MeasurementState.RETRY


def test_pipeline_requires_explicit_channel_for_multichannel_microphone():
    protocol = make_protocol()
    backend = FakeBackend(capture_rate=16_000, channels=2)
    backend.protocol = protocol
    session = make_ready_session()
    with pytest.raises(ValueError, match="explicitly"):
        execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 2, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 2),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
        )
    assert session.state is MeasurementState.PLAYBACK_CAPTURE


def test_pipeline_rejects_output_underflow_before_signal_analysis():
    protocol = make_protocol()
    backend = FakeBackend(capture_rate=16_000, underflows=1)
    backend.protocol = protocol
    session = make_ready_session()
    with pytest.raises(CapturePipelineError, match="output underflow"):
        execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
        )
    assert session.state is MeasurementState.RETRY


def test_pipeline_requires_matching_microphone_calibration_before_opening_devices():
    from awave_phasealign.microphone_calibration import parse_microphone_calibration

    protocol = make_protocol()
    backend = FakeBackend(capture_rate=16_000)
    backend.protocol = protocol
    session = make_ready_session()
    calibration = parse_microphone_calibration(
        "20,0\n100,0\n1000,0\n20000,0",
        source_name="mic.txt", orientation_deg=0,
    )
    session._microphone_calibration_identity = {
        "fingerprint": calibration.fingerprint,
        "orientation_deg": calibration.orientation_deg,
        "source_sha256": calibration.source_sha256,
        "source_name": calibration.source_name,
    }
    args = dict(
        input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
        output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
        input_format=AudioFormat(16_000, 1),
        output_format=AudioFormat(16_000, 2),
        protocol=protocol, session=session, context_fingerprint="ctx",
    )
    with pytest.raises(RuntimeError, match="requires its selected microphone calibration"):
        execute_protocol_capture(backend, **args)
    assert backend.events == []
    wrong = parse_microphone_calibration(
        "20,0.1\n100,0.1\n1000,0.1\n20000,0.1",
        source_name="other.txt", orientation_deg=0,
    )
    with pytest.raises(ValueError, match="does not match"):
        execute_protocol_capture(backend, microphone_calibration=wrong, **args)
    assert backend.events == []


def test_pipeline_moves_session_to_retry_when_input_stream_cannot_open():
    protocol = make_protocol()
    backend = FakeBackend(capture_rate=16_000)
    backend.protocol = protocol

    def fail_open_input(device, audio_format, *, queue_blocks=256):
        raise RuntimeError("device disappeared")

    backend.open_input = fail_open_input
    session = make_ready_session()
    with pytest.raises(CapturePipelineError, match="device disappeared"):
        execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
        )
    assert session.state is MeasurementState.RETRY


def test_right_reference_sweep_level_check_excludes_markers_on_same_channel():
    protocol = make_protocol(sweep_channel="right")
    backend = FakeBackend(capture_rate=16_000)
    backend.protocol = protocol
    session = make_ready_session()
    with pytest.raises(CapturePipelineError, match="integrity checks rejected"):
        execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
        )
    assert session.state is MeasurementState.RETRY


def make_ready_analysis():
    frequencies = np.array([100.0, 200.0, 300.0, 400.0])
    transfer = np.ones(4, dtype=np.complex128)
    frf = ComplexFrequencyResponse(
        frequencies_hz=frequencies,
        transfer=transfer,
        magnitude_db=np.zeros(4),
        phase_deg=np.zeros(4),
        time_origin_samples=0.0,
        valid_bins=np.ones(4, dtype=bool),
    )
    return CaptureAnalysis(
        clock_estimate=ClockEstimate(
            1.0, 0.0, MarkerDetection(0.0, 0.9), MarkerDetection(1000.0, 0.9),
        ),
        quality_report=QualityReport(True, (), 0.0, 0.9, 0.9, 0.0),
        corrected_recording=None,
        sweep_start_sample=100.0,
        deconvolution=None,
        frf=frf,
        broadband_snr_report=SweepSnrReport(30.0, 0.1, 0.001, 100, 100, True, ()),
        frequency_snr_report=FrequencyDependentSnrReport(
            (FrequencyBandSnr(100.0, 400.0, 30.0, 1.0, 0.001, True, None, 1.0),),
            True, 15.0, (),
        ),
        capture_sample_rate_hz=16_000,
        nominal_capture_to_playback_ratio=1.0,
    )


def test_band_limited_capture_is_not_vetoed_by_low_broadband_average():
    analysis = make_ready_analysis()
    low_broadband = replace(
        analysis.broadband_snr_report,
        snr_db=10.0,
        accepted=False,
        reasons=("broadband average is below the diagnostic threshold",),
    )
    band_valid_analysis = replace(
        analysis, broadband_snr_report=low_broadband,
    )

    assert not band_valid_analysis.broadband_snr_report.accepted
    assert band_valid_analysis.frequency_snr_report.accepted
    assert band_valid_analysis.capture_quality_ready


def test_pipeline_commits_three_valid_captures_then_stops_at_repeatability_gate(monkeypatch, tmp_path):
    import json
    import awave_phasealign.capture_pipeline as pipeline_module
    from awave_phasealign.session_logging import SessionLogger

    protocol = make_protocol()
    session = make_ready_session()
    analysis = make_ready_analysis()
    analyzed = []
    logger = SessionLogger.start(tmp_path)

    def fake_analyze(recording, received_protocol, *, capture_sample_rate):
        analyzed.append((len(recording), received_protocol, capture_sample_rate))
        return analysis

    monkeypatch.setattr(pipeline_module, "analyze_capture", fake_analyze)
    results = []
    for repeat in range(3):
        backend = FakeBackend(capture_rate=16_000, signal_value=0.1)
        backend.protocol = protocol
        if repeat:
            session.start_repeat_measurement()
        result = execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
            session_logger=logger,
        )
        results.append(result)

    assert len(analyzed) == 3
    assert all(rate == 16_000 for _, _, rate in analyzed)
    assert all(length == len(protocol.stereo) + 2400 for length, _, _ in analyzed)
    assert all(result.analysis is analysis for result in results)
    assert session.completed_repeats == 3
    assert session.remaining_repeats == 0
    assert len(session.responses) == 3
    assert session.state is MeasurementState.REPEATABILITY_CHECK
    logger.close()
    records = [json.loads(line) for line in logger.path.read_text(encoding='utf-8').splitlines()]
    events = [item['event'] for item in records]
    assert events.count('capture_preflight_passed') == 3
    assert events.count('capture_stream_integrity') == 3
    assert events.count('capture_analysis_completed') == 3
    assert events.count('operation_started') == 3
    assert events.count('operation_completed') == 3


def test_pipeline_rejects_analyzed_capture_that_fails_quality_gate(monkeypatch):
    import awave_phasealign.capture_pipeline as pipeline_module

    protocol = make_protocol()
    backend = FakeBackend(capture_rate=16_000, signal_value=0.1)
    backend.protocol = protocol
    session = make_ready_session()
    rejected = replace(
        make_ready_analysis(),
        quality_report=QualityReport(False, ("synthetic quality rejection",), 0.0, 0.9, 0.9, 0.0),
    )
    monkeypatch.setattr(pipeline_module, "analyze_capture", lambda *args, **kwargs: rejected)

    with pytest.raises(CapturePipelineError, match="single-capture quality gates"):
        execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
        )

    assert session.state is MeasurementState.RETRY
    assert session.completed_repeats == 0
    assert session.responses == ()


def test_pipeline_does_not_commit_capture_when_stream_cleanup_fails(monkeypatch):
    import awave_phasealign.capture_pipeline as pipeline_module

    protocol = make_protocol()
    backend = FakeBackend(capture_rate=16_000, signal_value=0.1)
    backend.protocol = protocol
    original_open = backend.open_input

    def open_input_with_close_failure(device, audio_format, *, queue_blocks=256):
        stream = original_open(device, audio_format, queue_blocks=queue_blocks)

        def fail_close():
            raise RuntimeError("capture stream close failed")

        stream.close = fail_close
        return stream

    backend.open_input = open_input_with_close_failure
    session = make_ready_session()
    analyzer_called = []
    monkeypatch.setattr(
        pipeline_module, "analyze_capture",
        lambda *args, **kwargs: analyzer_called.append(True),
    )

    with pytest.raises(CapturePipelineError, match="capture stream close failed") as error:
        execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
        )

    assert analyzer_called == []
    assert error.value.integrity is not None
    assert error.value.integrity.accepted
    assert session.state is MeasurementState.RETRY
    assert session.responses == ()



def test_pipeline_runs_real_analyzer_on_synthetic_reference_and_target_paths():
    """Exercise orchestration and the unmocked FRF analyzer in one capture."""
    sample_rate = 48_000
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate,
        sweep_duration_s=1.0,
        sweep_start_hz=100.0,
        sweep_end_hz=18_000.0,
        marker_gap_s=0.1,
        marker_post_gap_s=0.75,
        sweep_level=10 ** (-36.0 / 20.0),
    ))

    # The reference marker and target sweep travel through separate known
    # linear paths. Their relative direct-arrival delay is 140 samples.
    reference_ir = np.zeros(180)
    reference_ir[100] = 0.8
    target_ir = np.zeros(512)
    target_ir[240] = 1.0
    target_ir[420] = 0.25
    reference_path = np.convolve(protocol.stereo[:, 1], reference_ir)
    target_path = np.convolve(protocol.stereo[:, 0], target_ir)
    mixed = np.zeros(max(len(reference_path), len(target_path)))
    mixed[:len(reference_path)] += reference_path
    mixed[:len(target_path)] += target_path

    expected_frames = len(protocol.stereo) + round(0.150 * sample_rate)
    recording = np.zeros(expected_frames, dtype=np.float32)
    recording[:len(mixed)] = mixed.astype(np.float32)

    events = []

    class SyntheticCapture:
        def __init__(self):
            self.cursor = 0
            self.started = False

        def start(self):
            self.started = True
            events.append("capture.start")

        def read(self, timeout=None):
            assert self.started
            end = min(self.cursor + 1024, len(recording))
            if end <= self.cursor:
                raise TimeoutError("capture exhausted")
            start = self.cursor
            self.cursor = end
            return AudioBlock(
                recording[start:end].reshape(-1, 1).copy(),
                adc_time_s=start / sample_rate,
                callback_time_s=5.0 + start / sample_rate,
                input_overflow=False,
                status_text="",
            )

        def stop(self):
            events.append("capture.stop")

        def close(self):
            events.append("capture.close")

        @property
        def diagnostics(self):
            return CaptureDiagnostics(0, 0, ())

    class SyntheticPlayback:
        def start(self):
            events.append("playback.start")

        def wait(self, timeout=None):
            events.append("playback.wait")

        def stop(self):
            pass

        def close(self):
            events.append("playback.close")

        @property
        def diagnostics(self):
            return PlaybackDiagnostics(
                0, 1.0, len(protocol.stereo), len(protocol.stereo), True, (),
            )

    class SyntheticBackend:
        def __init__(self):
            self.capture = SyntheticCapture()

        def open_input(self, device, audio_format, *, queue_blocks=256):
            events.append("capture.open")
            return self.capture

        def open_output(self, device, audio_format, samples):
            events.append("playback.open")
            assert np.array_equal(samples, protocol.stereo.astype(np.float32))
            return SyntheticPlayback()

    backend = SyntheticBackend()
    session = make_ready_session()
    result = execute_protocol_capture(
        backend,
        input_device=AudioDevice(0, 0, "synthetic USB mic", "WASAPI", 1, 0, sample_rate, True, False),
        output_device=AudioDevice(1, 0, "synthetic stereo out", "WASAPI", 0, 2, sample_rate, False, True),
        input_format=AudioFormat(sample_rate, 1),
        output_format=AudioFormat(sample_rate, 2),
        protocol=protocol,
        session=session,
        context_fingerprint="ctx",
    )

    analysis = result.analysis
    assert np.array_equal(result.linearity_evidence.frf.transfer, analysis.frf.transfer, equal_nan=True)
    assert result.linearity_evidence.playback_level_dbfs == pytest.approx(-36.0)
    assert result.linearity_evidence.context_fingerprint == "ctx"
    assert result.linearity_evidence.sweep_channel == "left"
    assert result.integrity.accepted
    assert analysis.capture_quality_ready
    assert analysis.frf is not None
    assert analysis.deconvolution is not None
    assert session.completed_repeats == 1
    assert len(session.responses) == 1
    committed_frf = session.responses[0]
    assert np.array_equal(committed_frf.frequencies_hz, analysis.frf.frequencies_hz)
    assert np.array_equal(committed_frf.transfer, analysis.frf.transfer, equal_nan=True)
    assert np.array_equal(committed_frf.valid_bins, analysis.frf.valid_bins)
    assert session.state is MeasurementState.REPEAT_MEASUREMENT
    assert abs(
        analysis.deconvolution.detected_peak_sample
        - analysis.deconvolution.expected_linear_peak_sample - 140
    ) < 0.05

    frequencies = analysis.frf.frequencies_hz
    expected = np.exp(-2j * np.pi * frequencies * 140 / sample_rate) * (
        1.0 + 0.25 * np.exp(-2j * np.pi * frequencies * 180 / sample_rate)
    )
    valid = analysis.frf.valid_bins & (frequencies > 300) & (frequencies < 14_000)
    relative_error = np.abs(analysis.frf.transfer[valid] - expected[valid]) / np.maximum(
        np.abs(expected[valid]), 1e-12
    )
    assert np.max(relative_error) < 0.04
    assert events.index("capture.open") < events.index("playback.open")
    assert events.index("capture.start") < events.index("playback.start")
    assert events.index("playback.close") < events.index("capture.close")



def test_pipeline_rejects_reference_marker_level_mismatch_before_opening_streams():
    context = SummationMeasurementContext(
        system_context_fingerprint="system-v1",
        microphone_position_fingerprint="mic-fixed-v1",
        reference_path_fingerprint="right-cdt-v1",
        timebase_reference_fingerprint="dual-marker-v1",
        dsp_state_fingerprint="dsp-v1",
        playback_level_reference_fingerprint="fixed-marker-level-v1",
        playback_level_dbfs=-12.0,
        signal_chain_fingerprint="usb-mic-playback-v1",
        frequency_grid_fingerprint="frequency-grid-v1",
    )
    protocol = make_protocol()
    backend = FakeBackend(capture_rate=16_000)
    backend.protocol = protocol
    session = make_ready_session(context)
    with pytest.raises(ValueError, match="marker level differs"):
        execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
        )
    assert backend.events == []



def test_pipeline_user_cancellation_stops_playback_and_does_not_commit_repeat():
    from threading import Event

    protocol = make_protocol()
    backend = FakeBackend(capture_rate=16_000)
    backend.protocol = protocol
    session = make_ready_session()
    cancel_event = Event()

    # Set cancellation as soon as the first capture block is returned.
    class CancellingCapture:
        def __init__(self, wrapped):
            self.wrapped = wrapped

        def start(self):
            self.wrapped.start()

        def read(self, timeout=None):
            block = self.wrapped.read(timeout=timeout)
            cancel_event.set()
            return block

        def stop(self):
            self.wrapped.stop()

        def close(self):
            self.wrapped.close()

        @property
        def diagnostics(self):
            return self.wrapped.diagnostics

    original_open_input = backend.open_input

    def open_cancelling_input(device, audio_format, *, queue_blocks=256):
        return CancellingCapture(original_open_input(device, audio_format, queue_blocks=queue_blocks))

    backend.open_input = open_cancelling_input

    with pytest.raises(CapturePipelineError, match="cancelled by user"):
        execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
            cancel_event=cancel_event,
        )

    assert "playback.stop" in backend.events
    assert "playback.close" in backend.events
    assert "capture.close" in backend.events
    assert session.state is MeasurementState.RETRY
    assert session.completed_repeats == 0
    assert session.responses == ()



def test_pipeline_cancellation_during_output_open_never_starts_playback():
    from threading import Event

    protocol = make_protocol()
    backend = FakeBackend(capture_rate=16_000)
    backend.protocol = protocol
    session = make_ready_session()
    cancel_event = Event()
    original_open_output = backend.open_output

    def cancel_during_output_open(device, audio_format, samples):
        playback = original_open_output(device, audio_format, samples)
        cancel_event.set()
        return playback

    backend.open_output = cancel_during_output_open

    with pytest.raises(CapturePipelineError, match="cancelled while opening the output"):
        execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
            cancel_event=cancel_event,
        )

    assert "capture.start" not in backend.events
    assert "playback.start" not in backend.events
    assert "capture.close" in backend.events
    assert "playback.close" in backend.events
    assert session.state is MeasurementState.RETRY
    assert session.completed_repeats == 0



def test_summation_capture_rejects_protocol_channel_different_from_session_route():
    context = SummationMeasurementContext(
        system_context_fingerprint="system-v1",
        microphone_position_fingerprint="mic-fixed-v1",
        reference_path_fingerprint="right-cdt-v1",
        timebase_reference_fingerprint="dual-marker-v1",
        dsp_state_fingerprint="dsp-v1",
        playback_level_reference_fingerprint="fixed-marker-level-v1",
        playback_level_dbfs=-36.0,
        signal_chain_fingerprint="usb-mic-playback-v1",
        frequency_grid_fingerprint="frequency-grid-v1",
    )
    protocol = make_protocol(sweep_channel="right")
    backend = FakeBackend(capture_rate=16_000)
    backend.protocol = protocol
    session = make_ready_session(context)
    with pytest.raises(ValueError, match="differs from the session-bound"):
        execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
        )
    assert backend.events == []


def test_non_committing_group_capture_still_requires_frequency_snr_quality(monkeypatch):
    import awave_phasealign.capture_pipeline as pipeline_module

    protocol = make_protocol()
    backend = FakeBackend(capture_rate=16_000, signal_value=0.1)
    backend.protocol = protocol
    session = make_ready_session()
    analysis = make_ready_analysis()
    rejected_report = FrequencyDependentSnrReport(
        (FrequencyBandSnr(
            100.0, 400.0, 0.0, 1.0, 1.0, False,
            "frequency-band SNR is below the configured minimum", 1.0,
        ),),
        False, 15.0, ("100-400 Hz: SNR below minimum",),
    )
    rejected = replace(analysis, frequency_snr_report=rejected_report)
    assert not rejected.capture_quality_ready
    monkeypatch.setattr(pipeline_module, "analyze_capture", lambda *args, **kwargs: rejected)

    with pytest.raises(CapturePipelineError, match="single-capture quality gates"):
        execute_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            session=session,
            context_fingerprint="ctx",
            commit_to_session=False,
        )

    assert session.state is MeasurementState.RETRY
    assert session.completed_repeats == 0
    assert session.responses == ()
