import pytest

from awave_phasealign.a10d_dsp_state import A10DDSPState, A10DEmitterDSPState
from awave_phasealign.level_calibration import LevelCalibrationResult, LevelProbeReport
from awave_phasealign.workflow import MeasurementState
from awave_phasealign.a10d_guided_plan import build_a10d_measurement_workflow_stages
from awave_phasealign.acoustic_crossover import AcousticCrossoverConfig, AcousticFilter
from awave_phasealign.audio_backend import AudioDevice, AudioFormat
from awave_phasealign.guided_workflow import GuidedWorkflow
from awave_phasealign.project_autosave import A10DProjectAutosave
from awave_phasealign.session_preparation import (
    SessionPreparationError, prepare_a10d_emitter_session,
    prepare_and_add_a10d_emitter_session,
    confirmed_acoustic_crossover_from_workflow,
)
from awave_phasealign.summation_context import SummationMeasurementContext
from awave_phasealign.microphone_calibration import parse_microphone_calibration


def _fixtures(tmp_path=None):
    crossovers = tuple(
        AcousticCrossoverConfig(
            hpf=AcousticFilter(400, "Linkwitz-Riley", 24) if index in (0, 1) else None,
            lpf=None,
        )
        for index in range(7)
    )
    workflow = GuidedWorkflow(build_a10d_measurement_workflow_stages(crossovers))
    # Confirm the acoustic baseline, then CH1's route. A later route stage
    # intentionally changes the live DSP snapshot and invalidates this route.
    workflow.confirm_current_stage(tuple(a.action_id for a in workflow.pending_actions))
    workflow.advance()
    workflow.confirm_current_stage(tuple(a.action_id for a in workflow.pending_actions))
    dsp = A10DDSPState(tuple(
        (index, A10DEmitterDSPState(0.0, 0, 0)) for index in range(7)
    ), user_confirmed=True)
    context = SummationMeasurementContext(
        system_context_fingerprint="system-context-v1",
        microphone_position_fingerprint="mic-position-fixed-v1",
        reference_path_fingerprint="right-cdt-output-2-v1",
        timebase_reference_fingerprint="dual-acoustic-marker-v1",
        dsp_state_fingerprint=dsp.fingerprint(),
        playback_level_reference_fingerprint="fixed-marker-level-v1",
        playback_level_dbfs=-36.0,
        signal_chain_fingerprint="calibration-and-endpoints-v1",
        frequency_grid_fingerprint="frequency-grid-sha256-v1",
    )
    crossover = crossovers[0]
    input_device = AudioDevice(3, 0, "USB Measurement Mic", "Windows WASAPI", 1, 0, 48000.0, False, False)
    output_device = AudioDevice(5, 0, "Laptop Headphones", "Windows WASAPI", 0, 2, 48000.0, False, False)
    return workflow, dsp, context, crossover, input_device, output_device


def _evidence(data):
    workflow, dsp, context, crossover, input_device, output_device = data
    return dict(
        current_dsp_state=dsp,
        summation_context=context,
        acoustic_crossover=crossover,
        input_device=input_device,
        output_device=output_device,
        input_format=AudioFormat(48000, 1, "float32"),
        output_format=AudioFormat(48000, 2, "float32"),
        input_channel=0,
        microphone_calibration=parse_microphone_calibration(
            "# orientation_deg=0\n20,0\n100,0.2\n1000,0.4\n20000,0.5",
            source_name="EM-01_0deg.txt", orientation_deg=0,
        ),
    )


def test_session_preparation_requires_confirmed_emitter_route_and_preserves_a10d_mapping():
    data = _fixtures()
    workflow = data[0]
    # Route 0 is the current, explicitly confirmed route in this fixture.
    evidence = _evidence(data)
    session = prepare_a10d_emitter_session(workflow, 0, **evidence)
    assert session.speaker_id == "a10d_emitter_0"
    assert session.channel_group == (1,)
    assert session.sweep_channel == "left"
    assert session._routing_stage_id == "route-individual-emitter-0"
    assert session.microphone_calibration_fingerprint == evidence["microphone_calibration"].fingerprint
    assert session.microphone_calibration_provenance["orientation_deg"] == 0
    assert session.state is MeasurementState.LEVEL_CALIBRATION
    assert session._workflow.routing_confirmed is True
    session.validate_guided_routing()

    probe = LevelProbeReport(
        playback_level_dbfs=-36.0,
        captured_peak_dbfs=-18.0,
        signal_rms_dbfs=-21.0,
        noise_rms_dbfs=-55.0,
        snr_db=34.0,
        clipping_fraction=0.0,
        stable=True,
    )
    calibration = LevelCalibrationResult(
        accepted=True,
        selected_level_dbfs=-36.0,
        reports=(probe,),
        reasons=(),
        context_fingerprint=session.context_fingerprint,
    )
    session.level_calibration_finished(calibration)
    assert session.state is MeasurementState.PLAYBACK_CAPTURE
    assert session.selected_level_dbfs == -36.0


def test_session_preparation_rejects_missing_route_confirmation():
    data = _fixtures()
    workflow = GuidedWorkflow(build_a10d_measurement_workflow_stages((
        data[3], *tuple(
            AcousticCrossoverConfig() for _ in range(6)
        )
    )))
    workflow.confirm_current_stage(tuple(a.action_id for a in workflow.pending_actions))
    workflow.advance()
    with pytest.raises(SessionPreparationError, match="confirm the individual DSP route stage"):
        prepare_a10d_emitter_session(workflow, 0, **_evidence((workflow, *data[1:])))


def test_session_preparation_rejects_mismatched_dsp_context_and_missing_mic_calibration():
    data = _fixtures()
    evidence = _evidence(data)
    wrong_context = SummationMeasurementContext(
        system_context_fingerprint="system-context-v1",
        microphone_position_fingerprint="mic-position-fixed-v1",
        reference_path_fingerprint="right-cdt-output-2-v1",
        timebase_reference_fingerprint="dual-acoustic-marker-v1",
        dsp_state_fingerprint="stale-dsp-state",
        playback_level_reference_fingerprint="fixed-marker-level-v1",
        playback_level_dbfs=-36.0,
        signal_chain_fingerprint="calibration-and-endpoints-v1",
        frequency_grid_fingerprint="frequency-grid-sha256-v1",
    )
    with pytest.raises(SessionPreparationError, match="DSP fingerprint"):
        prepare_a10d_emitter_session(data[0], 0, **{**evidence, "summation_context": wrong_context})
    with pytest.raises(SessionPreparationError, match="microphone calibration"):
        prepare_a10d_emitter_session(data[0], 0, **{**evidence, "microphone_calibration": None})


def test_session_preparation_rejects_wrong_playback_format_and_input_channel():
    data = _fixtures()
    evidence = _evidence(data)
    with pytest.raises(SessionPreparationError, match="48 kHz stereo float32"):
        prepare_a10d_emitter_session(data[0], 0, **{**evidence, "output_format": AudioFormat(44100, 2)})
    with pytest.raises(SessionPreparationError, match="input channel"):
        prepare_a10d_emitter_session(data[0], 0, **{**evidence, "input_channel": 1})


def test_prepare_and_add_session_autosaves_and_restores_guided_binding(tmp_path):
    data = _fixtures()
    workflow = data[0]
    # The helper requires the exact project-owned workflow object.
    project = A10DProjectAutosave.create(
        tmp_path / "car.awaveproj", name="A10D test", workflow=workflow,
    )
    session = prepare_and_add_a10d_emitter_session(project, 0, **_evidence(data))
    assert project.project.sessions == (session,)
    project.close()

    restored = A10DProjectAutosave.open(tmp_path / "car.awaveproj")
    try:
        assert len(restored.project.sessions) == 1
        restored_session = restored.project.sessions[0]
        assert restored_session.context_fingerprint == session.context_fingerprint
        assert restored_session.channel_group == (1,)
        restored_session.validate_guided_routing()
    finally:
        restored.close()


def test_confirmed_acoustic_crossover_is_restored_from_project_baseline():
    data = _fixtures()
    crossover = confirmed_acoustic_crossover_from_workflow(data[0], 0)
    assert crossover.hpf.frequency_hz == 400
    assert crossover.hpf.filter_type == "Linkwitz-Riley"
    assert crossover.hpf.slope_db_oct == 24
    assert crossover.lpf is None


def test_confirmed_acoustic_crossover_rejects_unconfirmed_baseline():
    data = _fixtures()
    workflow = GuidedWorkflow(build_a10d_measurement_workflow_stages(tuple(
        AcousticCrossoverConfig() for _ in range(7)
    )))
    with pytest.raises(SessionPreparationError, match="confirm the seven-emitter"):
        confirmed_acoustic_crossover_from_workflow(workflow, 0)
