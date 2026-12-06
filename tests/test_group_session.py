import json
import numpy as np
import pytest

from awave_phasealign.session_logging import SessionLogger
from awave_phasealign.group_session import (
    EmitterExcitationRoute, GroupCaptureEvidence, GroupLevelCalibrationEvidence, GroupMeasurementSession, IndividualEmitterEvidence,
    build_system_summation_report,
)
from awave_phasealign.session import MeasurementSession, SessionLinearityValidation, SessionRepeatabilityResult
from awave_phasealign.level_calibration import LevelCalibrationResult, LevelProbeReport
from awave_phasealign.workflow import MeasurementState
from awave_phasealign.quality import assess_repeatability
from awave_phasealign.signal_protocol import ComplexFrequencyResponse
from awave_phasealign.summation_context import SummationMeasurementContext, frequency_grid_fingerprint
from awave_phasealign.summation_diagnostics import A10D_SUMMATION_GROUPS
from awave_phasealign.a10d_guided_plan import build_group_routing_stage
from awave_phasealign.guided_workflow import GuidedWorkflow, WorkflowAction, WorkflowStage


def _context():
    f = np.geomspace(30.0, 18000.0, 64)
    return SummationMeasurementContext(
        system_context_fingerprint="system-v1",
        microphone_position_fingerprint="mic-position-v1",
        reference_path_fingerprint="right-cdt-v1",
        timebase_reference_fingerprint="dual-marker-v1",
        dsp_state_fingerprint="post-correction-dsp-v1",
        playback_level_reference_fingerprint="marker-level-v1",
        playback_level_dbfs=-36.0,
        signal_chain_fingerprint="usb-chain-v1",
        frequency_grid_fingerprint=frequency_grid_fingerprint(f),
    )


def _frf(frequency, transfer):
    values = np.full(len(frequency), transfer, dtype=np.complex128)
    return ComplexFrequencyResponse(
        frequencies_hz=frequency.copy(),
        transfer=values,
        magnitude_db=np.full(len(frequency), 20.0 * np.log10(abs(transfer))),
        phase_deg=np.full(len(frequency), np.rad2deg(np.angle(transfer))),
        time_origin_samples=0.0,
        valid_bins=np.ones(len(frequency), dtype=bool),
    )



def _routes(active, overrides=None):
    overrides = overrides or {}
    return tuple(
        EmitterExcitationRoute(
            index, overrides.get(index, "right" if index == 1 else "left"),
            f"emitter-{index}-route",
        )
        for index in active
    )


def _group_calibration(context, active, channel, routing, level=-36.0, capture_context="system-v1", emitter_routes=None):
    calibration = LevelCalibrationResult(
        accepted=True, selected_level_dbfs=level,
        reports=(LevelProbeReport(
            playback_level_dbfs=level, captured_peak_dbfs=-18.0,
            signal_rms_dbfs=-24.0, noise_rms_dbfs=-60.0,
            snr_db=36.0, clipping_fraction=0.0, stable=True,
        ),), reasons=(), context_fingerprint=capture_context,
    )
    return GroupLevelCalibrationEvidence(
        calibration=calibration, context_fingerprint=capture_context,
        summation_context_fingerprint=context.fingerprint(),
        active_emitter_indices=active, sweep_channel=channel,
        routing_fingerprint=routing,
        emitter_routes=emitter_routes or _routes(active),
    )

def _individual(index, frequency, transfer):
    validation = SessionLinearityValidation(
        accepted=True, status="accepted",
        context_fingerprint=f"emitter-{index}-context",
        reference_path_fingerprint="right-cdt-v1",
        low_level_dbfs=-42.0, high_level_dbfs=-30.0,
        minimum_level_separation_db=6.0,
        low_level_calibration=None, high_level_calibration=None,
        low_level_captures=(), high_level_captures=(),
        low_repeatability=None, high_repeatability=None, comparison=None,
        threshold_basis="test-only", threshold_basis_fingerprint="test-basis",
        max_magnitude_delta_db=0.5, max_phase_delta_deg=5.0, reasons=(),
    )
    response = _frf(frequency, transfer)
    return IndividualEmitterEvidence(
        emitter_index=index,
        responses=(response, response),
        context_fingerprint=f"emitter-{index}-context",
        system_context_fingerprint="system-v1",
        summation_context_fingerprint=_context().fingerprint(),
        reference_path_fingerprint="right-cdt-v1",
        playback_level_dbfs=-36.0,
        linearity_validation=validation,
        repeatability_report=assess_repeatability((response, response)),
        routing_confirmed=True,
        excitation_route=EmitterExcitationRoute(index, "right" if index == 1 else "left", f"emitter-{index}-route"),
    )


def test_group_session_compares_measured_complex_sum_for_cdt_stereo(tmp_path):
    logger = SessionLogger.start(tmp_path)
    context = _context()
    frequency = np.geomspace(30.0, 18000.0, 64)
    left = 0.8 * np.exp(1j * 0.2)
    right = 0.6 * np.exp(-1j * 0.1)
    individual = {
        0: _individual(0, frequency, left),
        1: _individual(1, frequency, right),
    }
    session = GroupMeasurementSession(
        "cdt_stereo", individual_evidence=individual,
        individual_context=context, group_context=context,
        routing_fingerprint="cdt-left-right-confirmed",
        required_group_repeats=2,
        routing_confirmed=True,
        session_logger=logger,
    )
    combined = left + right
    for _ in range(2):
        session.add_capture(GroupCaptureEvidence(
            response=_frf(frequency, combined),
            context_fingerprint="system-v1",
            summation_context_fingerprint=context.fingerprint(),
            reference_path_fingerprint="right-cdt-v1",
            playback_level_dbfs=-36.0,
            active_emitter_indices=(0, 1),
            sweep_channel="both",
            routing_fingerprint="cdt-left-right-confirmed",
            level_calibration=_group_calibration(context, (0, 1), "both", "cdt-left-right-confirmed"),
            capture_context_fingerprint="system-v1",
        ))
    result = session.assess()
    assert result.status == "diagnostic_available"
    assert result.group_repeat_count == 2
    assert result.diagnostic.status == "available"
    logger.close()
    records = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    events = [item["event"] for item in records]
    assert events.count("group_measurement_session_created") == 1
    assert events.count("group_capture_committed") == 2
    assert events.count("group_measurement_assessed") == 1
    capture_event = next(item for item in records if item["event"] == "group_capture_committed")
    assert capture_event["details"]["active_emitter_indices"] == [0, 1]
    assert capture_event["details"]["sweep_channel"] == "both"
    assert capture_event["details"]["emitter_routes"] == [
        {"emitter_index": 0, "input_channel": "left", "routing_fingerprint": "emitter-0-route"},
        {"emitter_index": 1, "input_channel": "right", "routing_fingerprint": "emitter-1-route"},
    ]
    assessment = next(item for item in records if item["event"] == "group_measurement_assessed")
    assert assessment["details"]["diagnostic_status"] == "available"
    assert assessment["details"]["frequency_bin_count"] == 64
    assert assessment["details"]["weighted_rms_complex_residual_fraction"] == pytest.approx(0.0, abs=1e-12)
    assert result.diagnostic.weighted_rms_complex_residual_fraction == pytest.approx(0.0, abs=1e-14)
    assert len(result.level_calibrations) == 2
    assert all(item.calibration.selected_level_dbfs == -36.0 for item in result.level_calibrations)


def test_group_session_rejects_wrong_active_emitters_or_sweep_route():
    context = _context()
    frequency = np.geomspace(30.0, 18000.0, 64)
    individual = {
        0: _individual(0, frequency, 0.8 + 0j),
        1: _individual(1, frequency, 0.6 + 0j),
    }
    session = GroupMeasurementSession(
        "cdt_stereo", individual_evidence=individual,
        individual_context=context, group_context=context,
        routing_fingerprint="cdt-confirmed",
        routing_confirmed=True,
    )
    bad = GroupCaptureEvidence(
        response=_frf(frequency, 1.4 + 0j),
        context_fingerprint="system-v1",
        summation_context_fingerprint=context.fingerprint(),
        reference_path_fingerprint="right-cdt-v1",
        playback_level_dbfs=-36.0,
        active_emitter_indices=(0, 2),
        sweep_channel="left",
        routing_fingerprint="cdt-confirmed",
        level_calibration=_group_calibration(context, (0, 2), "left", "cdt-confirmed"),
        capture_context_fingerprint="system-v1",
    )
    with pytest.raises(ValueError, match="active emitter set"):
        session.add_capture(bad)


def test_group_session_rejects_group_level_outside_any_emitter_linearity_range():
    context = _context()
    frequency = np.geomspace(30.0, 18000.0, 64)
    individual = {
        0: _individual(0, frequency, 0.8 + 0j),
        1: _individual(1, frequency, 0.6 + 0j),
    }
    session = GroupMeasurementSession(
        "cdt_stereo", individual_evidence=individual,
        individual_context=context, group_context=context,
        routing_fingerprint="cdt-confirmed",
        routing_confirmed=True,
    )
    with pytest.raises(ValueError, match="outside emitter 0"):
        session.add_capture(GroupCaptureEvidence(
            response=_frf(frequency, 1.4 + 0j),
            context_fingerprint="system-v1",
            summation_context_fingerprint=context.fingerprint(),
            reference_path_fingerprint="right-cdt-v1",
            playback_level_dbfs=-24.0,
            active_emitter_indices=(0, 1),
            sweep_channel="both",
            routing_fingerprint="cdt-confirmed",
            level_calibration=_group_calibration(context, (0, 1), "both", "cdt-confirmed", -24.0),
            capture_context_fingerprint="system-v1",
        ))



def test_individual_evidence_factory_requires_accepted_post_correction_session():
    from awave_phasealign.quality import assess_repeatability

    context = _context()
    frequency = np.geomspace(30.0, 18000.0, 64)
    response = _frf(frequency, 0.8 + 0.1j)
    session = MeasurementSession(
        "CDT left post-correction",
        context_fingerprint="emitter-0-post-dsp",
        system_context_fingerprint="system-v1",
        channel_group=(1,),
        summation_context=context,
        sweep_channel="left",
        routing_fingerprint="emitter-0-route",
        required_repeats=2,
    )
    session.routing_prepared()
    session.confirm_routing()
    session._series.add(response)
    session._series.add(response)
    session._workflow.state = MeasurementState.RECOMMENDATION
    session._level_calibration = LevelCalibrationResult(
        accepted=True, selected_level_dbfs=-36.0,
        reports=(LevelProbeReport(
            playback_level_dbfs=-36.0, captured_peak_dbfs=-18.0,
            signal_rms_dbfs=-24.0, noise_rms_dbfs=-60.0,
            snr_db=36.0, clipping_fraction=0.0, stable=True,
        ),),
        reasons=(), context_fingerprint="emitter-0-post-dsp",
    )
    session._linearity_validation = SessionLinearityValidation(
        accepted=True, status="accepted",
        context_fingerprint="emitter-0-post-dsp",
        reference_path_fingerprint="right-cdt-v1",
        low_level_dbfs=-42.0, high_level_dbfs=-30.0,
        minimum_level_separation_db=6.0,
        low_level_calibration=None, high_level_calibration=None,
        low_level_captures=(), high_level_captures=(),
        low_repeatability=None, high_repeatability=None, comparison=None,
        threshold_basis="test-only", threshold_basis_fingerprint="test-basis",
        max_magnitude_delta_db=0.5, max_phase_delta_deg=5.0, reasons=(),
    )
    report = assess_repeatability((response, response))
    session._repeatability_result = SessionRepeatabilityResult(report, True, ())
    evidence = IndividualEmitterEvidence.from_measurement_session(session)
    assert evidence.emitter_index == 0
    assert evidence.system_context_fingerprint == "system-v1"
    assert evidence.summation_context_fingerprint == context.fingerprint()
    assert evidence.repeatability_report.accepted


def test_group_session_with_unstable_repeats_does_not_publish_sum_diagnostic():
    context = _context()
    frequency = np.geomspace(30.0, 18000.0, 64)
    individual = {
        0: _individual(0, frequency, 0.8 + 0j),
        1: _individual(1, frequency, 0.6 + 0j),
    }
    session = GroupMeasurementSession(
        "cdt_stereo", individual_evidence=individual,
        individual_context=context, group_context=context,
        routing_fingerprint="cdt-confirmed", routing_confirmed=True,
        required_group_repeats=2,
    )
    for transfer in (1.4 + 0j, -1.4 + 0j):
        session.add_capture(GroupCaptureEvidence(
            response=_frf(frequency, transfer),
            context_fingerprint="system-v1",
            summation_context_fingerprint=context.fingerprint(),
            reference_path_fingerprint="right-cdt-v1",
            playback_level_dbfs=-36.0,
            active_emitter_indices=(0, 1),
            sweep_channel="both",
            routing_fingerprint="cdt-confirmed",
            level_calibration=_group_calibration(context, (0, 1), "both", "cdt-confirmed"),
            capture_context_fingerprint="system-v1",
        ))
    result = session.assess()
    assert result.status == "group_repeatability_rejected"
    assert result.diagnostic is None



def test_system_summation_report_requires_and_assesses_all_five_groups():
    context = _context()
    frequency = np.geomspace(30.0, 18000.0, 64)
    transfers = (
        0.8 * np.exp(1j * 0.10),
        0.7 * np.exp(-1j * 0.08),
        0.6 * np.exp(1j * 0.15),
        0.55 * np.exp(-1j * 0.12),
        0.4 * np.exp(1j * 0.20),
        0.35 * np.exp(-1j * 0.18),
        0.5 * np.exp(1j * 0.02),
    )
    individual = {
        index: _individual(index, frequency, transfer)
        for index, transfer in enumerate(transfers)
    }
    sessions = {}
    for group_name, emitter_indices in A10D_SUMMATION_GROUPS:
        routing = f"{group_name}-route-confirmed"
        session = GroupMeasurementSession(
            group_name,
            individual_evidence={index: individual[index] for index in emitter_indices},
            individual_context=context,
            group_context=context,
            routing_fingerprint=routing,
            routing_confirmed=True,
            required_group_repeats=2,
        )
        expected = sum(transfers[index] for index in emitter_indices)
        group_routes = _routes(emitter_indices)
        for _ in range(2):
            session.add_capture(GroupCaptureEvidence(
                response=_frf(frequency, expected),
                context_fingerprint="system-v1",
                summation_context_fingerprint=context.fingerprint(),
                reference_path_fingerprint="right-cdt-v1",
                playback_level_dbfs=-36.0,
                active_emitter_indices=emitter_indices,
                sweep_channel=session.expected_sweep_channel,
                routing_fingerprint=routing,
                level_calibration=_group_calibration(context, emitter_indices, session.expected_sweep_channel, routing, emitter_routes=group_routes),
                capture_context_fingerprint="system-v1",
            ))
        sessions[group_name] = session

    report = build_system_summation_report(sessions)
    assert report.complete
    assert report.system_context_fingerprint == "system-v1"
    assert report.summation_context_fingerprint == context.fingerprint()
    assert report.individual_emitter_count == 7
    assert tuple(item.emitter_index for item in report.individual_evidence) == tuple(range(7))
    assert len(report.group_results) == 5
    assert report.diagnostics_available == 5
    assert report.inconclusive_or_rejected_groups == ()
    front_cdt = next(item for item in report.group_results if item.group_name == "front_midbass_plus_cdt")
    assert front_cdt.status == "diagnostic_available"
    assert all(len(item.level_calibrations) == 2 for item in report.group_results)


def test_system_summation_report_rejects_missing_group_measurement():
    with pytest.raises(ValueError, match="all five"):
        build_system_summation_report({})



def test_group_capture_rejects_nonfinite_complex_transfer():
    context = _context()
    frequency = np.geomspace(30.0, 18000.0, 64)
    response = _frf(frequency, 1.0 + 0j)
    response.transfer[12] = complex(float("nan"), 0.0)
    with pytest.raises(ValueError, match="FRF arrays or phase origin"):
        GroupCaptureEvidence(
            response=response,
            context_fingerprint="system-v1",
            summation_context_fingerprint=context.fingerprint(),
            reference_path_fingerprint="right-cdt-v1",
            playback_level_dbfs=-36.0,
            active_emitter_indices=(0, 1),
            sweep_channel="both",
            routing_fingerprint="nan-test-route",
            level_calibration=_group_calibration(context, (0, 1), "both", "nan-test-route"),
            capture_context_fingerprint="system-v1",
        )



def test_group_session_rejects_repeats_from_different_capture_contexts():
    context = _context()
    frequency = np.geomspace(30.0, 18000.0, 64)
    routing = "cdt-context-route"
    session = GroupMeasurementSession(
        "cdt_stereo",
        individual_evidence={
            0: _individual(0, frequency, 0.8 + 0j),
            1: _individual(1, frequency, 0.6 + 0j),
        },
        individual_context=context,
        group_context=context,
        routing_fingerprint=routing,
        routing_confirmed=True,
        required_group_repeats=2,
    )

    def capture(capture_context):
        return GroupCaptureEvidence(
            response=_frf(frequency, 1.4 + 0j),
            context_fingerprint="system-v1",
            summation_context_fingerprint=context.fingerprint(),
            reference_path_fingerprint="right-cdt-v1",
            playback_level_dbfs=-36.0,
            active_emitter_indices=(0, 1),
            sweep_channel="both",
            routing_fingerprint=routing,
            level_calibration=_group_calibration(
                context, (0, 1), "both", routing, capture_context=capture_context,
            ),
            capture_context_fingerprint=capture_context,
        )

    session.add_capture(capture("group-capture-context-A"))
    with pytest.raises(ValueError, match="same calibrated capture context"):
        session.add_capture(capture("group-capture-context-B"))



def test_group_calibration_rejects_emitter_route_not_driven_by_sweep_input():
    context = _context()
    with pytest.raises(ValueError, match="does not match the group sweep channel"):
        _group_calibration(
            context, (0, 1), "left", "route-mismatch",
            emitter_routes=(
                EmitterExcitationRoute(0, "left", "emitter-0-route"),
                EmitterExcitationRoute(1, "right", "emitter-1-route"),
            ),
        )



def test_front_midbass_plus_cdt_requires_synchronized_dual_channel_sweep():
    context = _context()
    frequency = np.geomspace(30.0, 18000.0, 64)
    indices = (0, 1, 2, 3)
    individual = {index: _individual(index, frequency, 0.5 + 0.1j) for index in indices}
    session = GroupMeasurementSession(
        "front_midbass_plus_cdt",
        individual_evidence=individual,
        individual_context=context,
        group_context=context,
        routing_fingerprint="front-cdt-dual-route",
        routing_confirmed=True,
        required_group_repeats=2,
    )
    assert session.expected_sweep_channel == "both"



def test_group_measurement_retains_actual_capture_but_blocks_sum_on_route_mismatch():
    context = _context()
    frequency = np.geomspace(30.0, 18000.0, 64)
    routing = "cdt-group-route"
    session = GroupMeasurementSession(
        "cdt_stereo",
        individual_evidence={
            0: _individual(0, frequency, 0.8 + 0j),
            1: _individual(1, frequency, 0.6 + 0j),
        },
        individual_context=context,
        group_context=context,
        routing_fingerprint=routing,
        routing_confirmed=True,
        required_group_repeats=2,
    )
    changed_routes = (
        EmitterExcitationRoute(0, "left", "emitter-0-route"),
        EmitterExcitationRoute(1, "left", "emitter-1-route"),
    )
    for _ in range(2):
        session.add_capture(GroupCaptureEvidence(
            response=_frf(frequency, 1.4 + 0j),
            context_fingerprint="system-v1",
            summation_context_fingerprint=context.fingerprint(),
            reference_path_fingerprint="right-cdt-v1",
            playback_level_dbfs=-36.0,
            active_emitter_indices=(0, 1),
            sweep_channel="both",
            routing_fingerprint=routing,
            level_calibration=_group_calibration(
                context, (0, 1), "both", routing, emitter_routes=changed_routes,
            ),
            capture_context_fingerprint="system-v1",
        ))
    result = session.assess()
    assert result.group_repeatability_report is not None
    assert result.group_repeatability_report.accepted
    assert result.diagnostic is None
    assert result.status == "emitter_excitation_route_mismatch"
    assert result.route_mismatched_emitters == (1,)


def test_group_session_requires_guided_routing_acknowledgement():
    context = _context()
    frequency = np.geomspace(30.0, 18000.0, 64)
    individual = {
        0: _individual(0, frequency, 0.8 + 0.1j),
        1: _individual(1, frequency, 0.6 - 0.1j),
    }
    stage = build_group_routing_stage("cdt_stereo")
    guided = GuidedWorkflow((stage,))
    arguments = dict(
        group_name="cdt_stereo",
        individual_evidence=individual,
        individual_context=context,
        group_context=context,
        routing_fingerprint="guided-cdt-route",
        routing_confirmed=True,
        guided_workflow=guided,
        routing_stage_id=stage.stage_id,
    )
    with pytest.raises(RuntimeError, match="not been user-confirmed"):
        GroupMeasurementSession(**arguments)
    guided.confirm_current_stage(tuple(action.action_id for action in guided.pending_actions))
    session = GroupMeasurementSession(**arguments)
    assert session.routing_confirmed
    assert session.routing_stage_id == stage.stage_id


def test_group_session_rejects_route_acknowledgement_overwritten_after_confirmation():
    context = _context()
    frequency = np.geomspace(30.0, 18000.0, 64)
    individual = {
        0: _individual(0, frequency, 0.8 + 0.1j),
        1: _individual(1, frequency, 0.6 - 0.1j),
    }
    route_stage = build_group_routing_stage("cdt_stereo")
    later_stage = WorkflowStage(
        "later-route-change",
        "Later routing change",
        (WorkflowAction(
            "change-input", "routing.playback_input", "routing",
            "Change the playback input", "left",
        ),),
    )
    guided = GuidedWorkflow((route_stage, later_stage))
    guided.confirm_current_stage(tuple(a.action_id for a in guided.pending_actions))
    session = GroupMeasurementSession(
        "cdt_stereo",
        individual_evidence=individual,
        individual_context=context,
        group_context=context,
        routing_fingerprint="guided-cdt-route",
        routing_confirmed=True,
        guided_workflow=guided,
        routing_stage_id=route_stage.stage_id,
    )
    guided.advance()
    guided.confirm_current_stage(("change-input",))
    with pytest.raises(RuntimeError, match="configuration has since changed"):
        session.validate_capture_level(-36.0)
    with pytest.raises(RuntimeError, match="configuration has since changed"):
        session.add_capture(None)
