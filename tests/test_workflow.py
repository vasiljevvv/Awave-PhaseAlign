import pytest

from awave_phasealign.workflow import MeasurementState, MeasurementWorkflow


def _ready_for_capture():
    workflow = MeasurementWorkflow("cdt-left")
    workflow.routing_prepared()
    workflow.confirm_routing()
    assert workflow.state is MeasurementState.LEVEL_CALIBRATION
    workflow.level_calibration_finished(True)
    return workflow


def test_measurement_cannot_start_before_level_calibration():
    workflow = MeasurementWorkflow("cdt-left")
    workflow.routing_prepared()
    workflow.confirm_routing()
    with pytest.raises(RuntimeError, match="level calibration"):
        workflow.capture_finished()
    assert workflow.state is MeasurementState.LEVEL_CALIBRATION


def test_failed_level_calibration_requires_retry_and_reconfirmation():
    workflow = MeasurementWorkflow("cdt-left")
    workflow.routing_prepared()
    workflow.confirm_routing()
    workflow.level_calibration_finished(False)
    assert workflow.state is MeasurementState.RETRY
    assert not workflow.level_calibration_confirmed
    workflow.restart_after_retry()
    assert workflow.state is MeasurementState.PREPARE_ROUTING
    assert not workflow.routing_confirmed


def test_successful_level_calibration_allows_capture_and_analysis():
    workflow = _ready_for_capture()
    assert workflow.level_calibration_confirmed
    workflow.capture_finished()
    assert workflow.state is MeasurementState.QUALITY_CHECK
    workflow.quality_result(True)
    assert workflow.state is MeasurementState.ANALYSIS


def test_level_calibration_cannot_be_confirmed_outside_its_state():
    workflow = MeasurementWorkflow("cdt-left")
    with pytest.raises(RuntimeError):
        workflow.level_calibration_finished(True)


def test_repeat_measurements_retain_confirmed_fixed_level():
    workflow = _ready_for_capture()
    workflow.capture_finished()
    workflow.quality_result(True)
    workflow.analysis_finished(True)
    assert workflow.state is MeasurementState.REPEAT_MEASUREMENT
    workflow.start_repeat_measurement()
    assert workflow.state is MeasurementState.PLAYBACK_CAPTURE
    assert workflow.level_calibration_confirmed
    workflow.capture_finished()
    workflow.quality_result(True)
    workflow.analysis_finished(True)
    workflow.start_repeat_measurement()
    workflow.capture_finished()
    workflow.quality_result(True)
    workflow.analysis_finished(True)
    assert workflow.state is MeasurementState.REPEATABILITY_CHECK


def test_retry_invalidates_routing_and_level_calibration():
    workflow = _ready_for_capture()
    workflow.capture_finished()
    workflow.quality_result(False)
    workflow.restart_after_retry()
    assert not workflow.routing_confirmed
    assert not workflow.level_calibration_confirmed
    assert workflow.state is MeasurementState.PREPARE_ROUTING


def test_invalid_speaker_id_and_repeat_count_are_rejected():
    with pytest.raises(ValueError):
        MeasurementWorkflow(" ")
    with pytest.raises(ValueError):
        MeasurementWorkflow("cdt-left", required_repeats=1)
    with pytest.raises(ValueError):
        MeasurementWorkflow("cdt-left", required_repeats=True)


def test_calibration_result_requires_boolean():
    workflow = MeasurementWorkflow("cdt-left")
    workflow.routing_prepared()
    workflow.confirm_routing()
    with pytest.raises(ValueError):
        workflow.level_calibration_finished(1)
