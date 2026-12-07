import io
import json
import zipfile

import pytest

from awave_phasealign.guided_workflow import (
    GuidedWorkflow, WorkflowAction, WorkflowStage,
)
from awave_phasealign.project_archive import (
    ProjectArchiveError, load_a10d_project, save_a10d_project,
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


def _session(workflow):
    session = MeasurementSession(
        "right_cdt", context_fingerprint="capture-context-v1",
        channel_group=(2,), guided_workflow=workflow,
        routing_stage_id="routing",
    )
    session.routing_prepared()
    session.confirm_routing()
    return session


def test_a10d_project_round_trip_restores_workflow_and_bound_sessions(tmp_path):
    workflow = _workflow()
    session = _session(workflow)
    path = tmp_path / "car.awaveproj"

    assert save_a10d_project(
        path, workflow=workflow, sessions=(session,), name="Changan UNI-S",
    ) == path

    restored = load_a10d_project(path)
    assert restored.name == "Changan UNI-S"
    assert restored.workflow.current_stage_confirmed
    assert restored.workflow.journal == workflow.journal
    assert len(restored.sessions) == 1
    assert restored.sessions[0].speaker_id == "right_cdt"
    assert restored.sessions[0].state == session.state
    restored.sessions[0].validate_guided_routing()


def test_a10d_project_round_trip_preserves_empty_project(tmp_path):
    workflow = _workflow()
    path = tmp_path / "empty.awaveproj"
    save_a10d_project(path, workflow=workflow, name="Empty")
    restored = load_a10d_project(path)
    assert restored.name == "Empty"
    assert restored.sessions == ()
    assert restored.workflow.journal == workflow.journal


def test_a10d_project_rejects_unknown_version(tmp_path):
    workflow = _workflow()
    path = tmp_path / "project.awaveproj"
    save_a10d_project(path, workflow=workflow, name="Test")
    changed = tmp_path / "future.awaveproj"
    with zipfile.ZipFile(path, "r") as source:
        manifest = json.loads(source.read("project.json"))
    manifest["version"] = 999
    with zipfile.ZipFile(changed, "w", compression=zipfile.ZIP_DEFLATED) as target:
        target.writestr("project.json", json.dumps(manifest))
    with pytest.raises(ProjectArchiveError, match="unsupported A10D project format"):
        load_a10d_project(changed)


def test_a10d_project_rejects_corrupted_nested_session(tmp_path):
    workflow = _workflow()
    session = _session(workflow)
    path = tmp_path / "project.awaveproj"
    save_a10d_project(path, workflow=workflow, sessions=(session,), name="Test")
    changed = tmp_path / "damaged.awaveproj"
    with zipfile.ZipFile(path, "r") as source:
        files = {name: source.read(name) for name in source.namelist()}
    nested_path = tmp_path / "nested.awavesq"
    with zipfile.ZipFile(
        io.BytesIO(files["sessions/session-000.awavesq"]), "r",
    ) as nested_source:
        manifest = json.loads(nested_source.read("manifest.json"))
        arrays = nested_source.read("arrays.npz")
    manifest["arrays_sha256"] = "0" * 64
    with zipfile.ZipFile(nested_path, "w", compression=zipfile.ZIP_DEFLATED) as nested_target:
        nested_target.writestr(
            "manifest.json",
            json.dumps(manifest, ensure_ascii=False, sort_keys=True),
        )
        nested_target.writestr("arrays.npz", arrays)
    files["sessions/session-000.awavesq"] = nested_path.read_bytes()
    with zipfile.ZipFile(changed, "w", compression=zipfile.ZIP_DEFLATED) as target:
        for name, data in files.items():
            target.writestr(name, data)
    with pytest.raises(ProjectArchiveError, match="cannot load A10D project"):
        load_a10d_project(changed)


def test_a10d_project_rejects_context_mismatch_for_any_nested_session(tmp_path):
    workflow = _workflow()
    session = _session(workflow)
    path = tmp_path / "project.awaveproj"
    save_a10d_project(path, workflow=workflow, sessions=(session,), name="Test")
    with pytest.raises(ProjectArchiveError, match="cannot load A10D project"):
        load_a10d_project(path, expected_context_fingerprint="different-context")


def test_a10d_project_rejects_unexpected_archive_entries(tmp_path):
    workflow = _workflow()
    path = tmp_path / "project.awaveproj"
    save_a10d_project(path, workflow=workflow, name="Test")
    changed = tmp_path / "extra.awaveproj"
    with zipfile.ZipFile(path, "r") as source:
        files = {name: source.read(name) for name in source.namelist()}
    files["unexpected.txt"] = b"unexpected"
    with zipfile.ZipFile(changed, "w", compression=zipfile.ZIP_DEFLATED) as target:
        for name, data in files.items():
            target.writestr(name, data)
    with pytest.raises(ProjectArchiveError, match="unexpected entries"):
        load_a10d_project(changed)



def test_a10d_project_restores_mixed_guided_and_standalone_sessions(tmp_path):
    workflow = _workflow()
    bound = _session(workflow)
    standalone = MeasurementSession(
        "subwoofer", context_fingerprint="sub-context-v1",
        channel_group=(7, 8),
    )
    path = tmp_path / "mixed.awaveproj"
    save_a10d_project(
        path, workflow=workflow, sessions=(bound, standalone), name="Mixed",
    )

    restored = load_a10d_project(path)
    assert len(restored.sessions) == 2
    restored.sessions[0].validate_guided_routing()
    assert restored.sessions[1]._guided_workflow is None



def test_project_restores_historical_sessions_after_later_routing_stage_changes_route(tmp_path):
    first = WorkflowStage(
        "left_route", "Маршрут левого входа",
        (WorkflowAction(
            "left_action", "routing.output", "routing",
            "Настроить левый маршрут", "left",
        ),),
    )
    second = WorkflowStage(
        "right_route", "Маршрут правого входа",
        (WorkflowAction(
            "right_action", "routing.output", "routing",
            "Настроить правый маршрут", "right",
        ),),
    )
    workflow = GuidedWorkflow((first, second))
    workflow.confirm_current_stage(("left_action",))
    left_session = MeasurementSession(
        "left_cdt", context_fingerprint="left-context",
        guided_workflow=workflow, routing_stage_id="left_route",
    )
    left_session.routing_prepared()
    left_session.confirm_routing()

    workflow.advance()
    workflow.confirm_current_stage(("right_action",))
    right_session = MeasurementSession(
        "right_cdt", context_fingerprint="right-context",
        guided_workflow=workflow, routing_stage_id="right_route",
    )
    right_session.routing_prepared()
    right_session.confirm_routing()

    path = tmp_path / "historical.awaveproj"
    save_a10d_project(
        path, workflow=workflow, sessions=(left_session, right_session),
        name="Historical routes",
    )
    restored = load_a10d_project(path)

    assert len(restored.sessions) == 2
    with pytest.raises(RuntimeError, match="configuration has since changed"):
        restored.sessions[0].validate_guided_routing()
    restored.sessions[1].validate_guided_routing()



def test_project_rejects_sessions_bound_to_a_different_workflow_object(tmp_path):
    project_workflow = _workflow()
    foreign_workflow = _workflow()
    session = _session(foreign_workflow)
    path = tmp_path / "mismatched.awaveproj"
    with pytest.raises(ValueError, match="exact workflow object"):
        save_a10d_project(
            path, workflow=project_workflow, sessions=(session,), name="Mismatch",
        )

def test_a10d_project_rejects_windows_backslash_paths(tmp_path):
    path = tmp_path / "unsafe.awaveproj"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("project.json", b"{}")
        archive.writestr(r"sessions\\..\\outside.awavesq", b"not a session")

    with pytest.raises(ProjectArchiveError, match="unsafe or oversized entry"):
        load_a10d_project(path)

