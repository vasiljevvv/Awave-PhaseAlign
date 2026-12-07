import pytest

from awave_phasealign.a10d_dsp_state import A10DDSPState, A10DEmitterDSPState


def _complete_state(*, user_confirmed=True):
    return A10DDSPState(
        tuple((index, A10DEmitterDSPState(0.0, 0, 0)) for index in range(7)),
        user_confirmed=user_confirmed,
    )


@pytest.mark.parametrize("delay", [-0.001, 15.001, float("nan"), float("inf"), True])
def test_emitter_state_rejects_invalid_delay(delay):
    with pytest.raises(ValueError):
        A10DEmitterDSPState(delay, 0, 0)


@pytest.mark.parametrize("polarity", [-180, 1, 90, True])
def test_emitter_state_rejects_invalid_polarity(polarity):
    with pytest.raises(ValueError):
        A10DEmitterDSPState(1.0, polarity, 0)


@pytest.mark.parametrize("phase", [-6, 1, 13, 366, True])
def test_emitter_state_rejects_invalid_phase_rotation(phase):
    with pytest.raises(ValueError):
        A10DEmitterDSPState(1.0, 0, phase)


def test_emitter_state_accepts_a10d_boundaries():
    assert A10DEmitterDSPState(0.0, 0, 0).delay_ms == 0.0
    assert A10DEmitterDSPState(15.0, 180, 360).phase_rotation_deg == 360


def test_unknown_or_incomplete_state_never_becomes_a_default_configuration():
    unknown = A10DDSPState()
    assert unknown.missing_emitter_indices == tuple(range(7))
    with pytest.raises(RuntimeError, match="not explicitly user-confirmed"):
        unknown.require_confirmed_complete()
    partial = A10DDSPState(((1, A10DEmitterDSPState(2.0, 0, 0)),), True)
    with pytest.raises(RuntimeError, match="incomplete"):
        partial.require_confirmed_complete()


def test_complete_state_expands_linked_subwoofer_as_one_physical_configuration():
    values = _complete_state().to_snapshot_values()
    assert values["dsp.output_7.delay_ms"] == values["dsp.output_8.delay_ms"]
    assert values["dsp.output_7.polarity_deg"] == values["dsp.output_8.polarity_deg"]
    assert values["dsp.output_7.phase_rotation_deg"] == values["dsp.output_8.phase_rotation_deg"]
    assert len(values) == 24


def test_state_round_trip_preserves_user_confirmation_and_values():
    state = A10DDSPState(
        tuple((index, A10DEmitterDSPState(float(index), 180 if index % 2 else 0, index * 6))
              for index in range(7)),
        user_confirmed=True,
    )
    assert A10DDSPState.from_dict(state.to_dict()) == state


def test_snapshot_import_requires_complete_linked_subwoofer_fields():
    values = _complete_state().to_snapshot_values()
    restored = A10DDSPState.from_snapshot_values(values, user_confirmed=True)
    assert restored.require_confirmed_complete() == _complete_state()
    values.pop("dsp.output_8.phase_rotation_deg")
    partial = A10DDSPState.from_snapshot_values(values, user_confirmed=True)
    assert 6 in partial.missing_emitter_indices
    with pytest.raises(RuntimeError, match="incomplete"):
        partial.require_confirmed_complete()


def test_snapshot_import_rejects_different_linked_subwoofer_settings():
    values = _complete_state().to_snapshot_values()
    values["dsp.output_8.delay_ms"] = 1.0
    with pytest.raises(ValueError, match="linked subwoofer"):
        A10DDSPState.from_snapshot_values(values, user_confirmed=True)


def test_confirmed_dsp_state_fingerprint_is_stable_and_tracks_every_physical_control():
    state = _complete_state()
    assert state.fingerprint() == _complete_state().fingerprint()
    changed = A10DDSPState(
        tuple(
            (index, A10DEmitterDSPState(1.0 if index == 6 else 0.0, 0, 0))
            for index in range(7)
        ),
        user_confirmed=True,
    )
    assert changed.fingerprint() != state.fingerprint()
    with pytest.raises(RuntimeError, match="not explicitly user-confirmed"):
        _complete_state(user_confirmed=False).fingerprint()



def test_project_setup_records_and_restores_explicit_initial_dsp_baseline():
    from awave_phasealign.ui.project_setup import (
        build_initial_workflow, confirmed_dsp_state_from_workflow,
    )

    crossovers = tuple(("OFF", "OFF") for _ in range(7))
    baseline = tuple(
        (str(index + 0.25), 180 if index % 2 else 0, index * 6)
        for index in range(7)
    )
    workflow = build_initial_workflow(
        crossovers, dsp_baseline_entries=baseline,
    )

    assert workflow.stages[0].stage_id == "confirm-initial-dsp-baseline"
    assert len(workflow.stages[0].actions) == 24
    assert workflow.stages[0].actions[-1].key == "dsp.output_8.phase_rotation_deg"
    with pytest.raises(RuntimeError, match="has not been user-confirmed"):
        confirmed_dsp_state_from_workflow(workflow)

    workflow.confirm_current_stage(tuple(
        action.action_id for action in workflow.pending_actions
    ))
    state = confirmed_dsp_state_from_workflow(workflow)
    assert state.require_confirmed_complete().user_confirmed
    assert state.as_emitter_dict()[0].delay_ms == 0.25
    assert state.as_emitter_dict()[6].phase_rotation_deg == 36
    values = state.to_snapshot_values()
    assert values["dsp.output_7.delay_ms"] == values["dsp.output_8.delay_ms"]
    assert values["dsp.output_7.polarity_deg"] == values["dsp.output_8.polarity_deg"]
    assert values["dsp.output_7.phase_rotation_deg"] == values["dsp.output_8.phase_rotation_deg"]


def test_confirmed_dsp_state_uses_latest_snapshot_after_initial_baseline():
    from awave_phasealign.guided_workflow import WorkflowAction, WorkflowStage
    from awave_phasealign.ui.project_setup import (
        build_initial_workflow, confirmed_dsp_state_from_workflow,
    )

    crossovers = tuple(("OFF", "OFF") for _ in range(7))
    baseline = tuple(("1.0", 0, 0) for _ in range(7))
    workflow = build_initial_workflow(crossovers, dsp_baseline_entries=baseline)
    workflow.confirm_current_stage(tuple(a.action_id for a in workflow.pending_actions))
    workflow.advance()

    # A later, user-confirmed physical adjustment supersedes the initial delay.
    update = WorkflowStage(
        "test-later-delay", "Later delay",
        (WorkflowAction(
            "change-ch1-delay", "dsp.output_1.delay_ms", "dsp",
            "Apply confirmed delay", 2.75,
        ),),
    )
    # Complete the existing workflow in order, then append the deferred stage.
    while not workflow.is_complete:
        if not workflow.current_stage_confirmed:
            workflow.confirm_current_stage(tuple(a.action_id for a in workflow.pending_actions))
        workflow.advance()
    workflow.append_stages((update,))
    workflow.confirm_current_stage(("change-ch1-delay",))

    restored = confirmed_dsp_state_from_workflow(workflow)
    assert restored.as_emitter_dict()[0].delay_ms == 2.75
    assert restored.as_emitter_dict()[1].delay_ms == 1.0


@pytest.mark.parametrize(
    "bad_row",
    [
        ("", 0, 0),
        ("15.01", 0, 0),
        ("2.0", 90, 0),
        ("2.0", 0, 7),
    ],
)
def test_project_setup_rejects_missing_or_unsupported_initial_dsp_values(bad_row):
    from awave_phasealign.ui.project_setup import build_initial_dsp_baseline_stage

    rows = tuple(("1.0", 0, 0) for _ in range(7))
    rows = rows[:3] + (bad_row,) + rows[4:]
    with pytest.raises((TypeError, ValueError)):
        build_initial_dsp_baseline_stage(rows)
