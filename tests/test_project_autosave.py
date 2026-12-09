from dataclasses import replace

import numpy as np
import pytest

from awave_phasealign.level_calibration import LevelCalibrationResult, LevelProbeReport
from awave_phasealign.quality import FrequencyBandSnr, FrequencyDependentSnrReport, SweepSnrReport
from awave_phasealign.signal_protocol import CaptureAnalysis, ComplexFrequencyResponse, QualityReport

from awave_phasealign.guided_workflow import (
    GuidedWorkflow, WorkflowAction, WorkflowStage,
)
from awave_phasealign.project_archive import load_a10d_project
from awave_phasealign.project_autosave import (
    A10DProjectAutosave, ProjectAutosaveError,
)
from awave_phasealign.session import MeasurementSession


def _workflow():
    stage = WorkflowStage(
        "routing", "Подтвердить маршрутизацию",
        (WorkflowAction(
            "route_action", "routing.output_2", "routing",
            "Подключить правый CDT к выходу 2", "right_cdt",
        ),),
    )
    workflow = GuidedWorkflow((stage,))
    workflow.confirm_current_stage(("route_action",))
    return workflow


def test_workflow_changes_are_checkpointed_and_restored(tmp_path):
    path = tmp_path / "car.awaveproj"
    workflow = GuidedWorkflow((
        WorkflowStage(
            "routing", "Подтвердить маршрутизацию",
            (WorkflowAction(
                "route_action", "routing.output_2", "routing",
                "Подключить правый CDT к выходу 2", "right_cdt",
            ),),
        ),
    ))
    autosave = A10DProjectAutosave.create(
        path, name="Changan UNI-S", workflow=workflow,
    )
    initial_count = autosave.save_count

    workflow.confirm_current_stage(("route_action",))
    assert autosave.save_count == initial_count + 1
    workflow.advance()

    restored = load_a10d_project(path)
    assert restored.workflow.is_complete
    assert restored.workflow.journal == workflow.journal
    assert autosave.save_count == initial_count + 2
    assert autosave.dirty is False
    autosave.close()


def test_session_changes_are_checkpointed_and_restored(tmp_path):
    path = tmp_path / "car.awaveproj"
    autosave = A10DProjectAutosave.create(
        path, name="Changan UNI-S", workflow=_workflow(),
    )
    session = MeasurementSession(
        "rear_left", context_fingerprint="rear-context",
        channel_group=(5,),
    )
    autosave.add_session(session)
    initial_count = autosave.save_count

    session.routing_prepared()
    session.confirm_routing()

    restored = load_a10d_project(path)
    assert len(restored.sessions) == 1
    assert restored.sessions[0].routing_confirmed
    assert autosave.save_count == initial_count + 2
    assert autosave.dirty is False
    autosave.close()


def test_open_resumes_autosaving_without_rewriting_until_change(tmp_path):
    path = tmp_path / "car.awaveproj"
    workflow = _workflow()
    original = A10DProjectAutosave.create(
        path, name="Changan UNI-S", workflow=workflow,
    )
    original.close()

    resumed = A10DProjectAutosave.open(path)
    assert resumed.dirty is False
    workflow = resumed.project.workflow
    workflow.advance()
    assert load_a10d_project(path).workflow.is_complete
    resumed.close()


def test_failed_checkpoint_is_visible_and_flush_can_retry(tmp_path, monkeypatch):
    import awave_phasealign.project_autosave as autosave_module

    path = tmp_path / "car.awaveproj"
    workflow = _workflow()
    manager = A10DProjectAutosave.create(
        path, name="Changan UNI-S", workflow=workflow,
    )
    real_save = autosave_module.save_a10d_project

    def fail_save(*args, **kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr(autosave_module, "save_a10d_project", fail_save)
    workflow.advance()
    assert manager.dirty is True
    assert "disk unavailable" in manager.last_error
    with pytest.raises(ProjectAutosaveError, match="disk unavailable"):
        manager.flush()

    monkeypatch.setattr(autosave_module, "save_a10d_project", real_save)
    assert manager.flush() == path
    assert manager.dirty is False
    assert manager.last_error is None
    manager.close()



def _accepted_capture():
    frequencies = np.linspace(100.0, 1000.0, 32)
    transfer = np.exp(1j * np.linspace(0.0, 0.2, len(frequencies)))
    frf = ComplexFrequencyResponse(
        frequencies_hz=frequencies,
        transfer=transfer,
        magnitude_db=20.0 * np.log10(np.abs(transfer)),
        phase_deg=np.rad2deg(np.angle(transfer)),
        time_origin_samples=0.0,
        valid_bins=np.ones(len(frequencies), dtype=bool),
    )
    return CaptureAnalysis(
        clock_estimate=None,
        quality_report=QualityReport(
            accepted=True, reasons=(), clipping_fraction=0.0,
            marker_1_peak=0.9, marker_2_peak=0.9, drift_ppm=0.0,
        ),
        corrected_recording=None, sweep_start_sample=None,
        deconvolution=None, frf=frf,
        broadband_snr_report=SweepSnrReport(
            snr_db=30.0, signal_rms=0.1, noise_rms=0.001,
            signal_sample_count=1000, noise_sample_count=500,
            accepted=True, reasons=(),
        ),
        ir_tail_report=None,
        frequency_snr_report=FrequencyDependentSnrReport(
            bands=(FrequencyBandSnr(
                100.0, 1000.0, 30.0, 1.0, 0.001, True, None, 0.0,
            ),),
            accepted=True, min_snr_db=15.0, reasons=(),
        ),
    )


def _calibration():
    return LevelCalibrationResult(
        accepted=True, selected_level_dbfs=-36.0,
        reports=(LevelProbeReport(
            playback_level_dbfs=-36.0, captured_peak_dbfs=-18.0,
            signal_rms_dbfs=-24.0, noise_rms_dbfs=-60.0,
            snr_db=36.0, clipping_fraction=0.0, stable=True,
        ),),
        reasons=(), context_fingerprint="capture-context-v1",
    )



def test_project_autosave_preserves_rejected_capture_diagnostics_after_restart(tmp_path):
    from awave_phasealign.workflow import MeasurementState

    path = tmp_path / "rejected-capture.awaveproj"
    manager = A10DProjectAutosave.create(
        path, name="Changan UNI-S", workflow=_workflow(),
    )
    session = MeasurementSession(
        "front_left", context_fingerprint="capture-context-v1",
        required_repeats=3, channel_group=(3,),
    )
    manager.add_session(session)
    session.routing_prepared()
    session.confirm_routing()
    session.level_calibration_finished(_calibration())

    accepted_shape = _accepted_capture()
    rejected_quality = replace(
        accepted_shape.quality_report,
        accepted=False,
        reasons=("capture quality gate rejected this attempt",),
    )
    rejected_capture = replace(accepted_shape, quality_report=rejected_quality)
    assert not session.record_capture(
        rejected_capture, context_fingerprint="capture-context-v1",
    )
    assert session.state is MeasurementState.RETRY
    assert session.responses == ()
    assert len(session.capture_quality_history) == 1
    assert not session.capture_quality_history[0].accepted
    manager.close()

    resumed = A10DProjectAutosave.open(path)
    restored = resumed.project.sessions[0]
    assert restored.state is MeasurementState.RETRY
    assert restored.completed_repeats == 0
    assert restored.responses == ()
    assert len(restored.capture_quality_history) == 1
    assert not restored.capture_quality_history[0].accepted
    assert restored.capture_quality_history[0].quality_report.reasons == (
        "capture quality gate rejected this attempt",
    )
    resumed.close()



def test_project_autosave_restores_partial_frf_series_and_continues(tmp_path):
    from awave_phasealign.workflow import MeasurementState

    path = tmp_path / "car.awaveproj"
    manager = A10DProjectAutosave.create(
        path, name="Changan UNI-S", workflow=_workflow(),
    )
    session = MeasurementSession(
        "front_left", context_fingerprint="capture-context-v1",
        required_repeats=3, channel_group=(3,),
    )
    manager.add_session(session)
    session.routing_prepared()
    session.confirm_routing()
    session.level_calibration_finished(_calibration())
    assert session.record_capture(
        _accepted_capture(), context_fingerprint="capture-context-v1",
    )
    assert session.state is MeasurementState.REPEAT_MEASUREMENT
    assert len(session.responses) == 1
    manager.close()

    resumed = A10DProjectAutosave.open(path)
    restored = resumed.project.sessions[0]
    assert restored.state is MeasurementState.REPEAT_MEASUREMENT
    assert restored.completed_repeats == 1
    assert len(restored.responses) == 1
    np.testing.assert_array_equal(
        restored.responses[0].transfer, session.responses[0].transfer,
    )

    restored.start_repeat_measurement()
    assert restored.record_capture(
        _accepted_capture(), context_fingerprint="capture-context-v1",
    )
    restored.start_repeat_measurement()
    assert restored.record_capture(
        _accepted_capture(), context_fingerprint="capture-context-v1",
    )
    result = restored.assess_series()
    assert result.accepted
    assert restored.state is MeasurementState.RECOMMENDATION
    assert len(restored.responses) == 3

    final_state = load_a10d_project(path).sessions[0]
    assert final_state.state is MeasurementState.RECOMMENDATION
    assert final_state.completed_repeats == 3
    assert final_state.repeatability_result.accepted
    assert len(final_state.responses) == 3
    resumed.close()
