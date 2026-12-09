from types import SimpleNamespace

import numpy as np
import pytest

from awave_phasealign.audio_backend import (
    AudioBlock, AudioDevice, AudioFormat, CaptureDiagnostics, PlaybackDiagnostics,
)
from awave_phasealign.capture_pipeline import execute_group_protocol_capture
from awave_phasealign.group_session import (
    EmitterExcitationRoute, GroupLevelCalibrationEvidence, GroupMeasurementSession, IndividualEmitterEvidence,
)
from awave_phasealign.level_calibration import LevelCalibrationResult, LevelProbeReport
from awave_phasealign.session import SessionLinearityValidation
from awave_phasealign.quality import assess_repeatability
from awave_phasealign.signal_protocol import ComplexFrequencyResponse, ProtocolConfig, build_protocol
from awave_phasealign.microphone_calibration import load_builtin_em01_calibration
from awave_phasealign.summation_context import SummationMeasurementContext, frequency_grid_fingerprint


class _Capture:
    def __init__(self, total_frames, rate):
        self.remaining = total_frames
        self.cursor = 0
        self.rate = rate

    def start(self):
        pass

    def read(self, timeout=None):
        count = min(1024, self.remaining)
        self.remaining -= count
        block = AudioBlock(
            np.full((count, 1), 0.01, dtype=np.float32),
            adc_time_s=self.cursor / self.rate,
            callback_time_s=10.0 + self.cursor / self.rate,
            input_overflow=False,
            status_text="",
        )
        self.cursor += count
        return block

    def stop(self):
        pass

    def close(self):
        pass

    @property
    def diagnostics(self):
        return CaptureDiagnostics(0, 0, ())


class _Playback:
    def __init__(self, frames):
        self.frames = frames

    def start(self):
        pass

    def wait(self, timeout=None):
        pass

    def stop(self):
        pass

    def close(self):
        pass

    @property
    def diagnostics(self):
        return PlaybackDiagnostics(0, 1.0, self.frames, self.frames, True, ())


class _Backend:
    def __init__(self, protocol):
        self.protocol = protocol
        self.opened = False

    def open_input(self, device, audio_format, *, queue_blocks=256):
        self.opened = True
        total = len(self.protocol.stereo) + int(0.150 * audio_format.sample_rate)
        return _Capture(total, audio_format.sample_rate)

    def open_output(self, device, audio_format, samples):
        return _Playback(len(samples))


def _context():
    f = np.geomspace(30.0, 7000.0, 64)
    return SummationMeasurementContext(
        system_context_fingerprint="system-v1",
        microphone_position_fingerprint="mic-v1",
        reference_path_fingerprint="right-cdt-v1",
        timebase_reference_fingerprint="dual-marker-v1",
        dsp_state_fingerprint="post-correction-v1",
        playback_level_reference_fingerprint="marker-cal-v1",
        playback_level_dbfs=-36.0,
        signal_chain_fingerprint="usb-v1",
        frequency_grid_fingerprint=frequency_grid_fingerprint(f),
    )


def _response(f, value):
    return ComplexFrequencyResponse(
        frequencies_hz=f.copy(),
        transfer=np.full(len(f), value, dtype=np.complex128),
        magnitude_db=np.full(len(f), 20 * np.log10(abs(value))),
        phase_deg=np.full(len(f), np.rad2deg(np.angle(value))),
        time_origin_samples=0.0,
        valid_bins=np.ones(len(f), dtype=bool),
    )


def _group_session(context, microphone_calibration=None):
    f = np.geomspace(30.0, 7000.0, 64)
    evidence = {}
    for index, value in ((0, 0.8 + 0j), (1, 0.6 + 0j)):
        validation = SessionLinearityValidation(
            accepted=True, status="accepted",
            context_fingerprint=f"emitter-{index}",
            reference_path_fingerprint="right-cdt-v1",
            low_level_dbfs=-42.0, high_level_dbfs=-30.0,
            minimum_level_separation_db=6.0,
            low_level_calibration=None, high_level_calibration=None,
            low_level_captures=(), high_level_captures=(),
            low_repeatability=None, high_repeatability=None, comparison=None,
            threshold_basis="test-only", threshold_basis_fingerprint="test-basis",
            max_magnitude_delta_db=0.5, max_phase_delta_deg=5.0, reasons=(),
        )
        response = _response(f, value)
        evidence[index] = IndividualEmitterEvidence(
            emitter_index=index, responses=(response, response),
            context_fingerprint=f"emitter-{index}",
            system_context_fingerprint="system-v1",
            summation_context_fingerprint=context.fingerprint(),
            reference_path_fingerprint="right-cdt-v1",
            playback_level_dbfs=-36.0,
            linearity_validation=validation,
            repeatability_report=assess_repeatability((response, response)),
            routing_confirmed=True,
            excitation_route=EmitterExcitationRoute(index, "right" if index == 1 else "left", f"emitter-{index}-route"),
            microphone_calibration_fingerprint=(
                microphone_calibration.fingerprint if microphone_calibration else None
            ),
            microphone_calibration_orientation_deg=(
                microphone_calibration.orientation_deg if microphone_calibration else None
            ),
            microphone_calibration_source_sha256=(
                microphone_calibration.source_sha256 if microphone_calibration else None
            ),
        )
    return GroupMeasurementSession(
        "cdt_stereo", individual_evidence=evidence,
        individual_context=context, group_context=context,
        routing_fingerprint="cdt-route-confirmed", required_group_repeats=2,
        routing_confirmed=True,
    )


def _calibration(level=-36.0):
    calibration = LevelCalibrationResult(
        accepted=True, selected_level_dbfs=level,
        reports=(LevelProbeReport(
            playback_level_dbfs=level, captured_peak_dbfs=level + 18.0,
            signal_rms_dbfs=level + 12.0, noise_rms_dbfs=-60.0,
            snr_db=level + 72.0, clipping_fraction=0.0, stable=True,
        ),),
        reasons=(), context_fingerprint="group-capture-context",
    )
    return GroupLevelCalibrationEvidence(
        calibration=calibration,
        context_fingerprint="group-capture-context",
        summation_context_fingerprint=_context().fingerprint(),
        active_emitter_indices=(0, 1),
        sweep_channel="both",
        routing_fingerprint="cdt-route-confirmed",
        emitter_routes=(
            EmitterExcitationRoute(0, "left", "emitter-0-route"),
            EmitterExcitationRoute(1, "right", "emitter-1-route"),
        ),
    )


def test_group_capture_pipeline_commits_only_group_evidence(monkeypatch):
    import awave_phasealign.capture_pipeline as pipeline

    context = _context()
    group = _group_session(context)
    f = np.geomspace(30.0, 7000.0, 64)
    combined_response = _response(f, 1.4 + 0j)
    monkeypatch.setattr(
        pipeline, "analyze_capture",
        lambda recording, protocol, *, capture_sample_rate: SimpleNamespace(
            quality=SimpleNamespace(accepted=True), capture_quality_ready=True, frf=combined_response,
        ),
    )
    protocol = build_protocol(ProtocolConfig(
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
        marker_level=10 ** (-36.0 / 20.0),
        sweep_level=10 ** (-36.0 / 20.0),
    ), sweep_channel="both")
    args = dict(
        input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
        output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
        input_format=AudioFormat(16_000, 1),
        output_format=AudioFormat(16_000, 2),
        protocol=protocol,
        group_session=group,
        calibration=_calibration(),
        context_fingerprint="group-capture-context",
    )
    for _ in range(2):
        result = execute_group_protocol_capture(_Backend(protocol), **args)
        assert result.analysis.frf is combined_response
    assert group.remaining_repeats == 0
    assert all(item.capture_context_fingerprint == "group-capture-context" for item in group._captures)
    assert all(item.context_fingerprint == group.system_context_fingerprint for item in group._captures)
    report = group.assess()
    assert report.diagnostic.weighted_rms_complex_residual_fraction == 0.0
    assert len(report.level_calibrations) == 2
    assert all(item.context_fingerprint == "group-capture-context" for item in report.level_calibrations)




def test_group_capture_requires_same_microphone_calibration_as_individual_frfs():
    context = _context()
    calibration = load_builtin_em01_calibration(orientation_deg=0)
    wrong_orientation = load_builtin_em01_calibration(orientation_deg=90)
    group = _group_session(context, microphone_calibration=calibration)
    protocol = build_protocol(ProtocolConfig(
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
        marker_level=10 ** (-36.0 / 20.0),
        sweep_level=10 ** (-36.0 / 20.0),
    ), sweep_channel="both")
    args = dict(
        input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
        output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
        input_format=AudioFormat(16_000, 1),
        output_format=AudioFormat(16_000, 2),
        protocol=protocol,
        group_session=group,
        calibration=_calibration(),
        context_fingerprint="group-capture-context",
    )
    backend = _Backend(protocol)
    with pytest.raises(RuntimeError, match="requires the microphone calibration"):
        execute_group_protocol_capture(backend, **args)
    assert not backend.opened
    with pytest.raises(ValueError, match="differs from individual"):
        execute_group_protocol_capture(
            backend, microphone_calibration=wrong_orientation, **args
        )
    assert not backend.opened


def test_group_capture_rejects_unvalidated_level_before_opening_audio_devices(monkeypatch):
    context = _context()
    group = _group_session(context)
    protocol = build_protocol(ProtocolConfig(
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
        marker_level=10 ** (-36.0 / 20.0),
        sweep_level=10 ** (-36.0 / 20.0),
    ), sweep_channel="both")
    backend = _Backend(protocol)
    with pytest.raises(ValueError, match="outside emitter 0"):
        execute_group_protocol_capture(
            backend,
            input_device=AudioDevice(0, 0, "mic", "WASAPI", 1, 0, 16_000, True, False),
            output_device=AudioDevice(1, 0, "out", "WASAPI", 0, 2, 16_000, False, True),
            input_format=AudioFormat(16_000, 1),
            output_format=AudioFormat(16_000, 2),
            protocol=protocol,
            group_session=group,
            calibration=_calibration(-24.0),
            context_fingerprint="group-capture-context",
        )
    assert not backend.opened
