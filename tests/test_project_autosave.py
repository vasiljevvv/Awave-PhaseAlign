import pytest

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
