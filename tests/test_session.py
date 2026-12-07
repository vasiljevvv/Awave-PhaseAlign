from dataclasses import replace
import json
import numpy as np
import pytest

from awave_phasealign.level_calibration import LevelCalibrationResult, LevelProbeReport
from awave_phasealign.acoustic_crossover import AcousticCrossoverConfig, AcousticFilter
from awave_phasealign.quality import (
    FrequencyBandSnr,
    FrequencyDependentSnrReport,
    MeasurementSeries,
    SweepSnrReport,
)
from awave_phasealign.session import LinearityCaptureEvidence, MeasurementSession
from awave_phasealign.session_logging import SessionLogger
from awave_phasealign.summation_context import SummationMeasurementContext, frequency_grid_fingerprint
from awave_phasealign.signal_protocol import (
    CaptureAnalysis,
    ComplexFrequencyResponse,
    QualityReport,
)
from awave_phasealign.workflow import MeasurementState
from awave_phasealign.guided_workflow import GuidedWorkflow, WorkflowAction, WorkflowStage


def _frf(*, phase_deg=0.0, frequencies=None, valid_range=None):
    f = (
        np.linspace(100.0, 1000.0, 32)
        if frequencies is None else np.asarray(frequencies, dtype=np.float64)
    )
    transfer = np.exp(1j * np.deg2rad(phase_deg)) * np.ones(len(f), dtype=np.complex128)
    valid = np.ones(len(f), dtype=bool)
    if valid_range is not None:
        valid[:] = False
        valid[slice(*valid_range)] = True
    return ComplexFrequencyResponse(
        frequencies_hz=f,
        transfer=transfer,
        magnitude_db=np.zeros(len(f)),
        phase_deg=np.full(len(f), phase_deg),
        time_origin_samples=0.0,
        valid_bins=valid,
    )



def _linearity_captures(responses, level, *, context="setup-v1", reference="right-cdt-v1", sweep_channel="left"):
    return tuple(
        LinearityCaptureEvidence(
            frf=response, playback_level_dbfs=level,
            context_fingerprint=context, reference_path_fingerprint=reference,
            sweep_channel=sweep_channel,
        )
        for response in responses
    )

def _analysis(*, phase_deg=0.0, ready=True, frequencies=None, valid_range=None, bands=((100.0, 1000.0),)):
    frf = _frf(
        phase_deg=phase_deg, frequencies=frequencies, valid_range=valid_range
    ) if ready else None
    quality = QualityReport(
        accepted=ready, reasons=() if ready else ("capture quality rejected",),
        clipping_fraction=0.0, marker_1_peak=0.9, marker_2_peak=0.9,
        drift_ppm=0.0,
    )
    broadband = SweepSnrReport(
        snr_db=30.0 if ready else 5.0, signal_rms=0.1, noise_rms=0.001,
        signal_sample_count=1000, noise_sample_count=500,
        accepted=ready, reasons=() if ready else ("low SNR",),
    )
    frequency = FrequencyDependentSnrReport(
        bands=tuple(FrequencyBandSnr(
            low, high, 30.0, 1.0, 0.001, ready,
            None if ready else "band SNR rejected",
            0.0 if ready else None,
        ) for low, high in bands),
        accepted=ready, min_snr_db=15.0,
        reasons=() if ready else ("band SNR rejected",),
    )
    return CaptureAnalysis(
        clock_estimate=None,
        quality_report=quality,
        corrected_recording=None,
        sweep_start_sample=None,
        deconvolution=None,
        frf=frf,
        broadband_snr_report=broadband,
        ir_tail_report=None,
        frequency_snr_report=frequency,
    )


def _level_result(context="setup-v1", *, accepted=True, selected=-36.0):
    return LevelCalibrationResult(
        accepted=accepted,
        selected_level_dbfs=selected if accepted else None,
        reports=(LevelProbeReport(
            playback_level_dbfs=selected if accepted else -36.0,
            captured_peak_dbfs=-18.0,
            signal_rms_dbfs=-24.0,
            noise_rms_dbfs=-60.0,
            snr_db=36.0,
            clipping_fraction=0.0,
            stable=True,
        ),) if accepted else (),
        reasons=() if accepted else ("no safe level found",),
        context_fingerprint=context,
    )



def _summation_context(frequencies, *, playback_level_dbfs=-36.0):
    return SummationMeasurementContext(
        system_context_fingerprint="system-v1",
        microphone_position_fingerprint="mic-fixed-v1",
        reference_path_fingerprint="right-cdt-v1",
        timebase_reference_fingerprint="dual-marker-v1",
        dsp_state_fingerprint="dsp-v1",
        playback_level_reference_fingerprint="fixed-level-v1",
        playback_level_dbfs=playback_level_dbfs,
        signal_chain_fingerprint="usb-mic-playback-v1",
        frequency_grid_fingerprint=frequency_grid_fingerprint(frequencies),
    )


def _ready_session(required_repeats=3, session_logger=None):
    session = MeasurementSession(
        "front_left", context_fingerprint="setup-v1",
        required_repeats=required_repeats, session_logger=session_logger,
    )
    session.routing_prepared()
    session.confirm_routing()
    session.level_calibration_finished(_level_result())
    return session


def test_session_uses_capture_gates_then_actual_repeatability_before_recommendation():
    session = _ready_session()
    for index in range(3):
        if index:
            session.start_repeat_measurement()
        assert session.record_capture(_analysis(), context_fingerprint="setup-v1")
        assert session.completed_repeats == index + 1

    assert session.state is MeasurementState.REPEATABILITY_CHECK
    result = session.assess_series()
    assert result.accepted
    assert result.report is not None
    assert result.report.measurement_count == 3
    assert session.state is MeasurementState.RECOMMENDATION

    session.recommendation_presented()
    session.confirm_manual_dsp_edit()
    session.verification_result(True)
    assert session.state is MeasurementState.COMPLETE


def test_session_rejects_bad_single_capture_without_adding_it_to_series():
    session = _ready_session()
    assert not session.record_capture(_analysis(ready=False), context_fingerprint="setup-v1")
    assert session.state is MeasurementState.RETRY
    assert session.responses == ()
    assert session.completed_repeats == 0


def test_session_failed_repeatability_blocks_recommendation_and_retry_resets_series():
    session = _ready_session(required_repeats=2)
    assert session.record_capture(_analysis(), context_fingerprint="setup-v1")
    session.start_repeat_measurement()
    assert session.record_capture(_analysis(phase_deg=90.0), context_fingerprint="setup-v1")
    assert session.state is MeasurementState.REPEATABILITY_CHECK

    result = session.assess_series()
    assert not result.accepted
    assert result.report is not None
    assert session.state is MeasurementState.RETRY

    session.restart_after_retry(context_fingerprint="setup-v2")
    assert session.state is MeasurementState.PREPARE_ROUTING
    assert session.responses == ()
    assert session.completed_repeats == 0


def test_session_frequency_grid_mismatch_does_not_consume_repeat_or_advance_state():
    session = _ready_session(required_repeats=2)
    assert session.record_capture(_analysis(), context_fingerprint="setup-v1")
    session.start_repeat_measurement()
    with pytest.raises(ValueError, match="frequency grid"):
        session.record_capture(
            _analysis(frequencies=np.linspace(101.0, 1001.0, 32)),
            context_fingerprint="setup-v1",
        )
    assert session.state is MeasurementState.PLAYBACK_CAPTURE
    assert session.completed_repeats == 1
    assert len(session.responses) == 1


def test_session_cannot_accept_capture_outside_playback_state():
    session = MeasurementSession("front_left", context_fingerprint="setup-v1")
    with pytest.raises(RuntimeError, match="PLAYBACK_CAPTURE"):
        session.record_capture(_analysis(), context_fingerprint="setup-v1")


def test_measurement_series_rejects_boolean_repeat_count():
    with pytest.raises(ValueError, match="required_repeats"):
        MeasurementSeries("front_left", required_repeats=True)



def test_session_rejects_context_change_between_repeats_without_consuming_capture():
    session = _ready_session(required_repeats=2)
    assert session.record_capture(_analysis(), context_fingerprint="setup-v1")
    session.start_repeat_measurement()
    with pytest.raises(ValueError, match="context changed"):
        session.record_capture(_analysis(), context_fingerprint="setup-v2")
    assert session.state is MeasurementState.PLAYBACK_CAPTURE
    assert session.completed_repeats == 1
    assert len(session.responses) == 1


def test_session_requires_nonempty_measurement_context_fingerprint():
    with pytest.raises(ValueError, match="context_fingerprint"):
        MeasurementSession("front_left", context_fingerprint=" ")



def test_session_fails_closed_when_series_repeatability_is_not_assessable(tmp_path):
    logger = SessionLogger.start(tmp_path)
    session = _ready_session(required_repeats=2, session_logger=logger)
    assert session.record_capture(
        _analysis(valid_range=(0, 3)), context_fingerprint="setup-v1"
    )
    session.start_repeat_measurement()
    assert session.record_capture(
        _analysis(valid_range=(10, 13)), context_fingerprint="setup-v1"
    )
    result = session.assess_series()
    assert not result.accepted
    assert result.report is None
    assert "no common valid bins" in result.reasons[0]
    assert session.state is MeasurementState.RETRY
    logger.close()
    records = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    failure = next(item for item in records if item["event"] == "repeatability_assessed")
    assert failure["details"]["accepted"] is False
    assert failure["details"]["status"] == "inconclusive"
    assert "no common valid bins" in failure["details"]["reasons"][0]



def test_capture_readiness_rejects_too_few_complex_frf_bins():
    analysis = _analysis(valid_range=(0, 2))
    assert not analysis.capture_quality_ready


def test_capture_readiness_requires_complex_frf_coverage_in_each_snr_band():
    analysis = _analysis(
        valid_range=(14, 32),
        bands=((100.0, 500.0),),
    )
    assert np.count_nonzero(analysis.frf.valid_bins) >= 3
    assert not analysis.capture_quality_ready



def test_session_snapshots_frfs_and_exposes_only_read_only_arrays():
    session = _ready_session(required_repeats=2)
    analysis = _analysis()
    assert session.record_capture(analysis, context_fingerprint="setup-v1")
    stored = session.responses[0]
    expected = stored.transfer.copy()

    # Mutating the caller-owned analysis after commit must not rewrite history.
    analysis.frf.transfer[:] = 7.0 + 2.0j
    analysis.frf.frequencies_hz[:] += 1.0
    np.testing.assert_array_equal(stored.transfer, expected)
    with pytest.raises(ValueError):
        stored.transfer[0] = 0.0
    with pytest.raises(ValueError):
        stored.frequencies_hz[0] = 0.0
    with pytest.raises(ValueError):
        stored.transfer.setflags(write=True)
    with pytest.raises(ValueError):
        stored.frequencies_hz.setflags(write=True)



def test_capture_readiness_rejects_empty_frequency_snr_band_list():
    analysis = _analysis(bands=())
    assert analysis.frequency_snr_report.accepted
    assert not analysis.capture_quality_ready



def test_session_rejects_level_calibration_for_different_context():
    session = MeasurementSession("front_left", context_fingerprint="setup-v1")
    session.routing_prepared()
    session.confirm_routing()
    with pytest.raises(ValueError, match="context does not match"):
        session.level_calibration_finished(_level_result("setup-v2"))
    assert session.state is MeasurementState.LEVEL_CALIBRATION


def test_session_rejects_boolean_instead_of_level_calibration_result():
    session = MeasurementSession("front_left", context_fingerprint="setup-v1")
    session.routing_prepared()
    session.confirm_routing()
    with pytest.raises(TypeError, match="LevelCalibrationResult"):
        session.level_calibration_finished(True)
    assert session.state is MeasurementState.LEVEL_CALIBRATION



def test_capture_readiness_rejects_inconsistent_accepted_band_snr_report():
    analysis = _analysis()
    report = analysis.frequency_snr_report
    inconsistent_band = replace(report.bands[0], snr_db=10.0)
    inconsistent_report = replace(report, bands=(inconsistent_band,))
    malformed = replace(analysis, frequency_snr_report=inconsistent_report)
    assert not malformed.capture_quality_ready



def test_session_rejects_accepted_level_calibration_without_probe_evidence():
    session = MeasurementSession("front_left", context_fingerprint="setup-v1")
    session.routing_prepared()
    session.confirm_routing()
    fabricated = LevelCalibrationResult(
        accepted=True,
        selected_level_dbfs=-36.0,
        reports=(),
        reasons=(),
        context_fingerprint="setup-v1",
    )
    with pytest.raises(ValueError, match="probe evidence"):
        session.level_calibration_finished(fabricated)
    assert session.state is MeasurementState.LEVEL_CALIBRATION



def test_session_exposes_exact_fixed_level_calibration_and_clears_it_on_retry():
    session = MeasurementSession(
        "front_left", context_fingerprint="setup-v1", required_repeats=2
    )
    assert session.level_calibration is None
    assert session.selected_level_dbfs is None

    session.routing_prepared()
    session.confirm_routing()
    calibration = _level_result(selected=-30.0)
    session.level_calibration_finished(calibration)

    assert session.level_calibration is calibration
    assert session.selected_level_dbfs == pytest.approx(-30.0)

    assert session.record_capture(_analysis(), context_fingerprint="setup-v1")
    session.start_repeat_measurement()
    assert session.selected_level_dbfs == pytest.approx(-30.0)
    assert session.level_calibration is calibration

    assert session.record_capture(_analysis(), context_fingerprint="setup-v1")
    assert session.assess_series().accepted
    session.recommendation_presented()
    session.confirm_manual_dsp_edit()
    session.verification_result(False)
    assert session.state is MeasurementState.RETRY

    session.restart_after_retry(context_fingerprint="setup-v2")
    assert session.level_calibration is None
    assert session.selected_level_dbfs is None


def test_retry_clears_shared_system_context_until_explicitly_reattested():
    session = MeasurementSession(
        "front_left", context_fingerprint="route-v1",
        system_context_fingerprint="system-v1",
    )
    session.routing_prepared()
    session.confirm_routing()
    session.level_calibration_finished(_level_result("route-v1"))
    session.record_capture_failure("synthetic capture failure")
    session.restart_after_retry(context_fingerprint="route-v2")
    assert session.system_context_fingerprint is None

    session.routing_prepared()
    session.confirm_routing()
    session.level_calibration_finished(_level_result("route-v2"))
    session.record_capture_failure("second synthetic capture failure")
    session.restart_after_retry(
        context_fingerprint="route-v3",
        system_context_fingerprint="system-v3",
    )
    assert session.system_context_fingerprint == "system-v3"



def test_context_bound_session_checks_actual_grid_and_calibrated_digital_level():
    frequencies = np.linspace(100.0, 1000.0, 32)
    context = _summation_context(frequencies)
    session = MeasurementSession(
        "front_left", context_fingerprint="setup-v1",
        system_context_fingerprint="system-v1",
        summation_context=context, required_repeats=2,
    )
    session.routing_prepared()
    session.confirm_routing()
    session.level_calibration_finished(_level_result(selected=-36.0))
    with pytest.raises(ValueError, match="frequency grid does not match"):
        session.record_capture(
            _analysis(frequencies=np.linspace(101.0, 1001.0, 32)),
            context_fingerprint="setup-v1",
        )
    assert session.state is MeasurementState.PLAYBACK_CAPTURE
    assert session.completed_repeats == 0
    assert session.record_capture(_analysis(), context_fingerprint="setup-v1")


def test_context_bound_session_allows_per_emitter_sweep_level_distinct_from_marker_level():
    frequencies = np.linspace(100.0, 1000.0, 32)
    session = MeasurementSession(
        "front_left", context_fingerprint="setup-v1",
        system_context_fingerprint="system-v1",
        summation_context=_summation_context(frequencies),
    )
    session.routing_prepared()
    session.confirm_routing()
    session.level_calibration_finished(_level_result(selected=-30.0))
    assert session.state is MeasurementState.PLAYBACK_CAPTURE
    assert session.selected_level_dbfs == -30.0


def test_context_bound_retry_requires_new_full_context():
    frequencies = np.linspace(100.0, 1000.0, 32)
    context = _summation_context(frequencies)
    session = MeasurementSession(
        "front_left", context_fingerprint="setup-v1",
        system_context_fingerprint="system-v1",
        summation_context=context,
    )
    session.routing_prepared()
    session.confirm_routing()
    session.level_calibration_finished(_level_result())
    session.record_capture_failure("synthetic capture failure")
    with pytest.raises(ValueError, match="new summation_context"):
        session.restart_after_retry(context_fingerprint="setup-v2")
    session.restart_after_retry(
        context_fingerprint="setup-v2",
        system_context_fingerprint="system-v1",
        summation_context=_summation_context(frequencies),
    )



def test_multi_level_linearity_requires_repeatability_at_both_levels_and_accepts_linear_chain():
    frequencies = np.linspace(100.0, 1000.0, 32)
    session = MeasurementSession(
        "front_left", context_fingerprint="setup-v1",
        summation_context=_summation_context(frequencies),
    )
    low = _linearity_captures((_frf(), _frf()), -42.0)
    high = _linearity_captures((_frf(), _frf()), -30.0)
    result = session.assess_linearity(
        low, high,
        low_level_calibration=_level_result(selected=-42.0),
        high_level_calibration=_level_result(selected=-30.0),
        low_level_dbfs=-42.0, high_level_dbfs=-30.0,
        minimum_level_separation_db=6.0,
        context_fingerprint="setup-v1",
        reference_path_fingerprint="right-cdt-v1",
        threshold_basis="Synthetic unit-test limits only; production limits require measured uncertainty budget",
        threshold_basis_fingerprint="test-basis-v1",
        max_magnitude_delta_db=0.5, max_phase_delta_deg=5.0,
        repeatability_min_relative_magnitude_db=-40.0,
        repeatability_max_magnitude_std_p95_db=1.0,
        repeatability_max_phase_std_p95_deg=15.0,
        repeatability_max_phase_std_max_deg=45.0,
        repeatability_min_phase_consistency_p05=0.95,
        min_compared_bins=12,
    )
    assert result.accepted
    assert result.low_repeatability.accepted
    assert result.high_repeatability.accepted
    assert result.comparison.accepted
    assert session.linearity_validation is result
    assert result.low_level_calibration.selected_level_dbfs == pytest.approx(-42.0)
    assert result.high_level_calibration.selected_level_dbfs == pytest.approx(-30.0)


def test_multi_level_linearity_rejects_level_dependent_compression():
    frequencies = np.linspace(100.0, 1000.0, 32)
    session = MeasurementSession(
        "front_left", context_fingerprint="setup-v1",
        summation_context=_summation_context(frequencies),
    )
    low = _linearity_captures((_frf(), _frf()), -42.0)
    compressed = _frf()
    compressed.transfer[:] *= 10 ** (-1.0 / 20.0)
    compressed_repeat = _frf()
    compressed_repeat.transfer[:] *= 10 ** (-1.0 / 20.0)
    high = _linearity_captures((compressed, compressed_repeat), -30.0)
    result = session.assess_linearity(
        low, high,
        low_level_calibration=_level_result(selected=-42.0),
        high_level_calibration=_level_result(selected=-30.0),
        low_level_dbfs=-42.0, high_level_dbfs=-30.0,
        minimum_level_separation_db=6.0,
        context_fingerprint="setup-v1",
        reference_path_fingerprint="right-cdt-v1",
        threshold_basis="Synthetic unit-test limits only",
        threshold_basis_fingerprint="test-basis-v1",
        max_magnitude_delta_db=0.5, max_phase_delta_deg=5.0,
        repeatability_min_relative_magnitude_db=-40.0,
        repeatability_max_magnitude_std_p95_db=1.0,
        repeatability_max_phase_std_p95_deg=15.0,
        repeatability_max_phase_std_max_deg=45.0,
        repeatability_min_phase_consistency_p05=0.95,
        min_compared_bins=12,
    )
    assert not result.accepted
    assert any("level-dependent response" in reason for reason in result.reasons)


def test_multi_level_linearity_requires_two_repeats_per_level_and_matching_context():
    frequencies = np.linspace(100.0, 1000.0, 32)
    session = MeasurementSession(
        "front_left", context_fingerprint="setup-v1",
        summation_context=_summation_context(frequencies),
    )
    kwargs = dict(
        low_level_calibration=_level_result(selected=-42.0),
        high_level_calibration=_level_result(selected=-30.0),
        low_level_dbfs=-42.0, high_level_dbfs=-30.0,
        minimum_level_separation_db=6.0,
        context_fingerprint="setup-v1",
        reference_path_fingerprint="right-cdt-v1",
        threshold_basis="Synthetic unit-test limits only",
        threshold_basis_fingerprint="test-basis-v1",
        max_magnitude_delta_db=0.5, max_phase_delta_deg=5.0,
        repeatability_min_relative_magnitude_db=-40.0,
        repeatability_max_magnitude_std_p95_db=1.0,
        repeatability_max_phase_std_p95_deg=15.0,
        repeatability_max_phase_std_max_deg=45.0,
        repeatability_min_phase_consistency_p05=0.95,
    )
    with pytest.raises(ValueError, match="at least two independent repeats"):
        session.assess_linearity(_linearity_captures((_frf(),), -42.0), _linearity_captures((_frf(), _frf()), -30.0), **kwargs)
    with pytest.raises(ValueError, match="context does not match"):
        session.assess_linearity(_linearity_captures((_frf(), _frf()), -42.0), _linearity_captures((_frf(), _frf()), -30.0),
                                 **{**kwargs, "context_fingerprint": "changed"})



def test_multi_level_linearity_reports_inconclusive_when_repeatability_has_no_common_bins():
    frequencies = np.linspace(100.0, 1000.0, 32)
    session = MeasurementSession(
        "front_left", context_fingerprint="setup-v1",
        summation_context=_summation_context(frequencies),
    )
    low = _linearity_captures((_frf(valid_range=(0, 5)), _frf(valid_range=(10, 15))), -42.0)
    high = _linearity_captures((_frf(), _frf()), -30.0)
    result = session.assess_linearity(
        low, high,
        low_level_calibration=_level_result(selected=-42.0),
        high_level_calibration=_level_result(selected=-30.0),
        low_level_dbfs=-42.0, high_level_dbfs=-30.0,
        minimum_level_separation_db=6.0,
        context_fingerprint="setup-v1",
        reference_path_fingerprint="right-cdt-v1",
        threshold_basis="Synthetic unit-test limits only",
        threshold_basis_fingerprint="test-basis-v1",
        max_magnitude_delta_db=0.5, max_phase_delta_deg=5.0,
        repeatability_min_relative_magnitude_db=-40.0,
        repeatability_max_magnitude_std_p95_db=1.0,
        repeatability_max_phase_std_p95_deg=15.0,
        repeatability_max_phase_std_max_deg=45.0,
        repeatability_min_phase_consistency_p05=0.95,
        min_compared_bins=12,
    )
    assert not result.accepted
    assert result.status == "inconclusive"
    assert result.comparison is None



def test_linearity_rejects_capture_evidence_with_wrong_level_or_sweep_route():
    frequencies = np.linspace(100.0, 1000.0, 32)
    session = MeasurementSession(
        "front_left", context_fingerprint="setup-v1",
        summation_context=_summation_context(frequencies),
    )
    low = _linearity_captures((_frf(), _frf()), -42.0)
    high = _linearity_captures((_frf(), _frf()), -30.0)
    kwargs = dict(
        low_level_calibration=_level_result(selected=-42.0),
        high_level_calibration=_level_result(selected=-30.0),
        low_level_dbfs=-42.0, high_level_dbfs=-30.0,
        minimum_level_separation_db=6.0,
        context_fingerprint="setup-v1",
        reference_path_fingerprint="right-cdt-v1",
        threshold_basis="Synthetic unit-test limits only",
        threshold_basis_fingerprint="test-basis-v1",
        max_magnitude_delta_db=0.5, max_phase_delta_deg=5.0,
        repeatability_min_relative_magnitude_db=-40.0,
        repeatability_max_magnitude_std_p95_db=1.0,
        repeatability_max_phase_std_p95_deg=15.0,
        repeatability_max_phase_std_max_deg=45.0,
        repeatability_min_phase_consistency_p05=0.95,
    )
    bad_level = (replace(high[0], playback_level_dbfs=-29.0), high[1])
    with pytest.raises(ValueError, match="captured sweep does not match"):
        session.assess_linearity(low, bad_level, **kwargs)
    bad_route = (replace(high[0], sweep_channel="right"), high[1])
    with pytest.raises(ValueError, match="same sweep channel"):
        session.assess_linearity(low, bad_route, **kwargs)



def test_linearity_capture_evidence_owns_read_only_frF_snapshot():
    source = _frf()
    evidence = LinearityCaptureEvidence(
        frf=source, playback_level_dbfs=-36.0,
        context_fingerprint="setup-v1",
        reference_path_fingerprint="right-cdt-v1",
        sweep_channel="left",
    )
    source.transfer[0] = 99.0 + 0.0j
    assert evidence.frf.transfer[0] == pytest.approx(1.0 + 0.0j)
    with pytest.raises(ValueError):
        evidence.frf.transfer[0] = 2.0 + 0.0j


def test_measurement_session_requires_guided_routing_acknowledgement_before_capture():
    route_stage = WorkflowStage(
        "route-right-cdt",
        "Route right CDT reference",
        (
            WorkflowAction(
                "confirm-route", "routing.output_2.enabled", "routing",
                "Keep the right CDT connected to DSP output 2", True,
            ),
        ),
    )
    guided = GuidedWorkflow((route_stage,))
    session = MeasurementSession(
        "right-cdt",
        context_fingerprint="ctx",
        guided_workflow=guided,
        routing_stage_id="route-right-cdt",
    )
    session.routing_prepared()
    with pytest.raises(RuntimeError, match="not been user-confirmed"):
        session.confirm_routing()
    guided.confirm_current_stage(("confirm-route",))
    session.confirm_routing()
    assert session.routing_confirmed
    assert session.state is MeasurementState.LEVEL_CALIBRATION


def test_measurement_session_rechecks_guided_route_before_capture_if_workflow_changes():
    stages = (
        WorkflowStage(
            "route-left", "Route left",
            (WorkflowAction("left", "routing.input", "routing", "Use left", "left"),),
        ),
        WorkflowStage(
            "route-right", "Route right",
            (WorkflowAction("right", "routing.input", "routing", "Use right", "right"),),
        ),
    )
    guided = GuidedWorkflow(stages)
    session = MeasurementSession(
        "speaker",
        context_fingerprint="ctx",
        guided_workflow=guided,
        routing_stage_id="route-left",
    )
    session.routing_prepared()
    guided.confirm_current_stage(("left",))
    session.confirm_routing()
    guided.advance()
    guided.confirm_current_stage(("right",))
    with pytest.raises(RuntimeError, match="configuration has since changed"):
        session.validate_guided_routing()
    # Direct session APIs must reject stale routing too, not only the capture pipeline.
    with pytest.raises(RuntimeError, match="configuration has since changed"):
        session.level_calibration_finished(None)
    with pytest.raises(RuntimeError, match="configuration has since changed"):
        session.start_repeat_measurement()


def test_session_log_captures_route_crossover_and_level_probe_metadata(tmp_path):
    logger = SessionLogger.start(tmp_path)
    crossover = AcousticCrossoverConfig(
        hpf=AcousticFilter(400.0, "Linkwitz-Riley", 24.0),
        lpf=None,
    )
    session = MeasurementSession(
        "front_left", context_fingerprint="setup-v1",
        channel_group=(3,), sweep_channel="left",
        routing_fingerprint="route-front-left-v1",
        acoustic_crossover=crossover,
        session_logger=logger,
    )
    session.routing_prepared()
    session.confirm_routing()
    session.level_calibration_finished(_level_result(selected=-36.0))
    logger.close()

    records = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    created = next(item for item in records if item["event"] == "measurement_session_created")
    assert created["details"]["channel_group"] == [3]
    assert created["details"]["sweep_channel"] == "left"
    assert created["details"]["acoustic_crossover"]["hpf"] == {
        "frequency_hz": 400.0,
        "filter_type": "Linkwitz-Riley",
        "slope_db_oct": 24.0,
    }
    prepared = next(item for item in records if item["event"] == "routing_prepared")
    assert prepared["details"]["routing_fingerprint"] == "route-front-left-v1"
    calibration = next(item for item in records if item["event"] == "level_calibration_finished")
    assert calibration["details"]["probes"][0]["playback_level_dbfs"] == -36.0
    assert calibration["details"]["probes"][0]["snr_db"] == 36.0



def test_measurement_session_can_attach_and_detach_runtime_logger():
    events = []

    class Logger:
        def event(self, name, **details):
            events.append((name, details))

    session = MeasurementSession("speaker", context_fingerprint="ctx")
    logger = Logger()
    session.set_session_logger(logger)
    session.routing_prepared()
    session.set_session_logger(None)

    assert events[0][0] == "measurement_session_logger_attached"
    assert events[1][0] == "routing_prepared"
    assert session._session_logger is None


def test_measurement_session_rejects_invalid_runtime_logger():
    session = MeasurementSession("speaker", context_fingerprint="ctx")
    with pytest.raises(TypeError, match="event"):
        session.set_session_logger(object())



def test_session_capture_retry_preserves_prior_accepted_measurements():
    session = _ready_session(required_repeats=2)
    assert session.record_capture(_analysis(), context_fingerprint="setup-v1")
    assert session.completed_repeats == 1
    session.start_repeat_measurement()
    session.record_capture_failure("synthetic transient capture failure")
    assert session.state is MeasurementState.RETRY

    session.resume_capture_after_retry()

    assert session.state is MeasurementState.PLAYBACK_CAPTURE
    assert session.completed_repeats == 1
    assert len(session.responses) == 1
    assert session.selected_level_dbfs == -36.0
    assert session.record_capture(_analysis(), context_fingerprint="setup-v1")
    assert session.state is MeasurementState.REPEATABILITY_CHECK
    assert len(session.responses) == 2
