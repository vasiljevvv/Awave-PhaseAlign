from pathlib import Path

from awave_phasealign.ui.presentation import EMITTERS, project_summary


def test_emitter_map_matches_physical_a10d_channel_layout():
    assert tuple(channels for _name, channels in EMITTERS) == (
        "CH1", "CH2", "CH3", "CH4", "CH5", "CH6", "CH7 + CH8",
    )
    assert len(EMITTERS) == 7
    assert "правый reference" in EMITTERS[1][0]
    assert "сабвуфер" in EMITTERS[6][0]


def test_project_summary_uses_persisted_workflow_state():
    class Workflow:
        is_complete = False
        stages = (object(), object(), object())
        journal = (object(),)
        current_stage = type("Stage", (), {"title": "Проверка акустики"})()

    project = type("Project", (), {"name": "UNI-S", "workflow": Workflow(), "sessions": (1, 2)})()
    assert project_summary(project) == {
        "name": "UNI-S", "sessions": 2, "stage_count": 3,
        "confirmed_count": 1, "current_stage": "Проверка акустики",
    }


def test_all_desktop_entrypoint_and_ui_modules_compile_without_qt_runtime():
    root = Path(__file__).resolve().parents[1]
    sources = [root / "src" / "awave_phasealign" / "__main__.py"]
    sources.extend(sorted((root / "src" / "awave_phasealign" / "ui").glob("*.py")))
    assert sources
    for source in sources:
        compile(source.read_text(encoding="utf-8"), str(source), "exec")



def test_response_plot_data_preserves_invalid_frequency_gaps():
    import numpy as np
    from types import SimpleNamespace
    from awave_phasealign.ui.presentation import response_plot_data

    response = SimpleNamespace(
        frequencies_hz=np.array([20.0, 40.0, 80.0, 160.0]),
        magnitude_db=np.array([-2.0, -1.0, np.nan, 0.5]),
        phase_deg=np.array([-180.0, -90.0, 0.0, np.inf]),
        valid_bins=np.array([True, True, True, True]),
    )
    frequencies, magnitude = response_plot_data(response, "magnitude")
    assert frequencies.tolist() == [20.0, 40.0, 80.0, 160.0]
    assert magnitude[:2].tolist() == [-2.0, -1.0]
    assert np.isnan(magnitude[2])
    assert magnitude[3] == 0.5

    _, phase = response_plot_data(response, "phase")
    assert phase[:2].tolist() == [-180.0, -90.0]
    assert np.isnan(phase[3])


def test_response_plot_data_rejects_mismatched_arrays_and_unknown_mode():
    import numpy as np
    import pytest
    from types import SimpleNamespace
    from awave_phasealign.ui.presentation import response_plot_data

    response = SimpleNamespace(
        frequencies_hz=np.array([20.0, 40.0]),
        magnitude_db=np.array([0.0]),
        phase_deg=np.array([0.0, 10.0]),
        valid_bins=np.array([True, True]),
    )
    with pytest.raises(ValueError, match="matching shapes"):
        response_plot_data(response, "magnitude")
    with pytest.raises(ValueError, match="mode"):
        response_plot_data(response, "unknown")


def test_audio_format_options_only_offer_driver_confirmed_compatible_formats():
    from awave_phasealign.audio_backend import AudioFormat
    from awave_phasealign.ui.audio_formats import format_options, format_label

    offered = (
        AudioFormat(48_000, 2, "float32"),
        AudioFormat(44_100, 1, "int16"),
        AudioFormat(48_000, 2, "int16"),
        AudioFormat(96_000, 2, "float32", exclusive=True),
    )
    inputs = format_options(offered, "input")
    outputs = format_options(offered, "output")
    assert inputs[0] == AudioFormat(48_000, 2, "float32")
    assert outputs == (
        AudioFormat(48_000, 2, "float32"),
        AudioFormat(96_000, 2, "float32", exclusive=True),
    )
    assert "WASAPI Exclusive" in format_label(outputs[1])


def test_audio_format_options_reject_unknown_direction_and_ignore_incompatible_output():
    import pytest
    from awave_phasealign.audio_backend import AudioFormat
    from awave_phasealign.ui.audio_formats import format_options

    assert format_options((AudioFormat(48_000, 1, "float32"),), "output") == ()
    with pytest.raises(ValueError, match="direction"):
        format_options((), "monitor")



def test_input_channel_options_expose_each_physical_channel_without_averaging():
    from awave_phasealign.audio_backend import AudioFormat
    from awave_phasealign.ui.audio_formats import input_channel_options

    assert input_channel_options(AudioFormat(48_000, 1)) == ((0, "Входной канал 1"),)
    assert input_channel_options(AudioFormat(48_000, 4)) == (
        (0, "Входной канал 1"),
        (1, "Входной канал 2"),
        (2, "Входной канал 3"),
        (3, "Входной канал 4"),
    )


def test_input_channel_options_reject_invalid_format():
    import pytest
    from awave_phasealign.ui.audio_formats import input_channel_options

    with pytest.raises(TypeError, match="AudioFormat"):
        input_channel_options(object())


def test_build_session_protocol_uses_confirmed_calibration_and_reference_levels():
    from awave_phasealign.audio_backend import AudioFormat
    from awave_phasealign.level_calibration import LevelCalibrationResult, LevelProbeReport
    from awave_phasealign.session import MeasurementSession
    from awave_phasealign.summation_context import SummationMeasurementContext
    from awave_phasealign.ui.capture_setup import build_session_protocol
    from awave_phasealign.workflow import MeasurementState

    context = SummationMeasurementContext(
        system_context_fingerprint="system",
        microphone_position_fingerprint="mic-position",
        reference_path_fingerprint="reference-path",
        timebase_reference_fingerprint="timebase",
        dsp_state_fingerprint="dsp",
        playback_level_reference_fingerprint="marker-level",
        playback_level_dbfs=-30.0,
        signal_chain_fingerprint="chain",
        frequency_grid_fingerprint="frequency-grid",
    )
    session = MeasurementSession(
        "CDT-left", context_fingerprint="session-context",
        system_context_fingerprint="system", channel_group=(1,),
        summation_context=context, sweep_channel="left",
        routing_fingerprint="confirmed-route",
    )
    session.routing_prepared()
    session.confirm_routing()
    report = LevelProbeReport(
        playback_level_dbfs=-24.0, captured_peak_dbfs=-18.0,
        signal_rms_dbfs=-30.0, noise_rms_dbfs=-55.0,
        snr_db=25.0, clipping_fraction=0.0, stable=True,
    )
    session.level_calibration_finished(LevelCalibrationResult(
        accepted=True, selected_level_dbfs=-24.0, reports=(report,),
        reasons=(), context_fingerprint="session-context",
    ))
    assert session.state is MeasurementState.PLAYBACK_CAPTURE
    protocol = build_session_protocol(session, AudioFormat(48_000, 2, "float32"))
    assert protocol.sample_rate == 48_000
    assert protocol.sweep_channel == "left"
    assert abs(float(protocol.stereo.max()) - 10 ** (-24.0 / 20.0)) < 1e-6
    assert session.state is MeasurementState.PLAYBACK_CAPTURE


def test_build_session_protocol_rejects_unconfirmed_or_incompatible_setup():
    import pytest
    from awave_phasealign.audio_backend import AudioFormat
    from awave_phasealign.session import MeasurementSession
    from awave_phasealign.ui.capture_setup import build_session_protocol

    session = MeasurementSession("CDT-left", context_fingerprint="ctx")
    with pytest.raises(RuntimeError, match="PLAYBACK_CAPTURE"):
        build_session_protocol(session, AudioFormat(48_000, 2, "float32"))


def test_repeat_capture_setup_is_read_only_until_user_starts_capture():
    from awave_phasealign.audio_backend import AudioFormat
    from awave_phasealign.level_calibration import LevelCalibrationResult, LevelProbeReport
    from awave_phasealign.session import MeasurementSession
    from awave_phasealign.summation_context import SummationMeasurementContext
    from awave_phasealign.ui.capture_setup import build_session_protocol, prepare_session_capture
    from awave_phasealign.workflow import MeasurementState

    context = SummationMeasurementContext(
        system_context_fingerprint="system",
        microphone_position_fingerprint="mic-position",
        reference_path_fingerprint="reference-path",
        timebase_reference_fingerprint="timebase",
        dsp_state_fingerprint="dsp",
        playback_level_reference_fingerprint="marker-level",
        playback_level_dbfs=-30.0,
        signal_chain_fingerprint="chain",
        frequency_grid_fingerprint="frequency-grid",
    )
    session = MeasurementSession(
        "CDT-left", context_fingerprint="session-context",
        system_context_fingerprint="system", channel_group=(1,),
        summation_context=context, sweep_channel="left",
        routing_fingerprint="confirmed-route",
    )
    session.routing_prepared()
    session.confirm_routing()
    report = LevelProbeReport(
        playback_level_dbfs=-24.0, captured_peak_dbfs=-18.0,
        signal_rms_dbfs=-30.0, noise_rms_dbfs=-55.0,
        snr_db=25.0, clipping_fraction=0.0, stable=True,
    )
    session.level_calibration_finished(LevelCalibrationResult(
        accepted=True, selected_level_dbfs=-24.0, reports=(report,),
        reasons=(), context_fingerprint="session-context",
    ))
    session._workflow.state = MeasurementState.REPEAT_MEASUREMENT
    output = AudioFormat(48_000, 2, "float32")

    # Readiness refreshes may construct the protocol but must not mutate workflow state.
    build_session_protocol(session, output)
    assert session.state is MeasurementState.REPEAT_MEASUREMENT

    protocol = prepare_session_capture(session, output)
    assert protocol.sweep_channel == "left"
    assert session.state is MeasurementState.PLAYBACK_CAPTURE



def test_project_setup_parses_explicit_acoustic_filter_entries():
    import pytest
    from awave_phasealign.ui.project_setup import parse_acoustic_filter_entry

    assert parse_acoustic_filter_entry(" OFF ") is None
    item = parse_acoustic_filter_entry("400; Linkwitz-Riley; 24")
    assert item.frequency_hz == 400
    assert item.filter_type == "Linkwitz-Riley"
    assert item.slope_db_oct == 24
    with pytest.raises(ValueError, match="OFF"):
        parse_acoustic_filter_entry("400; Linkwitz-Riley")
    with pytest.raises(ValueError, match="numeric"):
        parse_acoustic_filter_entry("four hundred; LR; 24")


def test_initial_project_workflow_requires_seven_explicit_crossover_rows():
    import pytest
    from awave_phasealign.ui.project_setup import build_initial_workflow

    with pytest.raises(ValueError, match="seven"):
        build_initial_workflow((("OFF", "OFF"),))
    entries = (
        ("400; Linkwitz-Riley; 24", "OFF"),
        ("400; Linkwitz-Riley; 24", "OFF"),
        ("70; Linkwitz-Riley; 24", "400; Linkwitz-Riley; 24"),
        ("70; Linkwitz-Riley; 24", "400; Linkwitz-Riley; 24"),
        ("OFF", "OFF"),
        ("OFF", "OFF"),
        ("OFF", "70; Linkwitz-Riley; 24"),
    )
    workflow = build_initial_workflow(entries)
    assert workflow.current_stage.stage_id == "record-acoustic-crossover-baseline"
    assert len(workflow.stages) == 12
