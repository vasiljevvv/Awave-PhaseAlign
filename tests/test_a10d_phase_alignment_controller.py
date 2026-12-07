from types import SimpleNamespace

import numpy as np
import pytest

from awave_phasealign.a10d_dsp_state import A10DDSPState, A10DEmitterDSPState
from awave_phasealign.a10d_guided_plan import _PHYSICAL_DELAY_STAGE_ID
from awave_phasealign.a10d_phase_alignment_controller import A10DPhaseAlignmentController
from awave_phasealign.guided_workflow import GuidedWorkflow, WorkflowAction, WorkflowStage


def _confirmed_physical_workflow(state):
    actions = []
    for channel, value in state.to_snapshot_values().items():
        if channel.endswith(".delay_ms"):
            actions.append(WorkflowAction(
                "confirm-" + channel, channel, "dsp", "Confirm physical delay", value,
            ))
    actions.append(WorkflowAction(
        "confirm-arrival-evidence",
        "alignment.physical_delay_measurements",
        "verification",
        "Confirm seven-emitter arrival evidence",
        "all_seven_emitters_microphone_arrivals_confirmed",
    ))
    workflow = GuidedWorkflow((WorkflowStage(
        _PHYSICAL_DELAY_STAGE_ID, "Physical delay", tuple(actions),
    ),))
    workflow.confirm_current_stage(tuple(item.action_id for item in workflow.pending_actions))
    workflow.advance()
    return workflow


def _state():
    return A10DDSPState(
        tuple((index, A10DEmitterDSPState(0.0, 0, 0)) for index in range(7)),
        user_confirmed=True,
    )


def test_controller_locks_phase_optimizer_before_post_delay_confirmation(monkeypatch):
    state = _state()
    controller = A10DPhaseAlignmentController(_confirmed_physical_workflow(state), state)

    def should_not_run(*args, **kwargs):
        pytest.fail("optimizer must not run before post-delay confirmation")

    monkeypatch.setattr(
        "awave_phasealign.a10d_phase_alignment_controller.optimize_measured_system",
        should_not_run,
    )
    with pytest.raises(RuntimeError, match="locked"):
        controller.optimize_phase(
            (), delay_candidates_ms=np.array([0.0]), alignment_scope="front_stage",
        )
    assert controller.phase_optimization_unlocked is False


def test_controller_requires_completed_initial_workflow():
    state = _state()
    pending = GuidedWorkflow((WorkflowStage(
        "initial-measurement", "Initial", (
            WorkflowAction("a", "initial.done", "verification", "Complete", True),
        ),
    ),))
    with pytest.raises(RuntimeError, match="workflow must be complete"):
        A10DPhaseAlignmentController(pending, state)


def test_controller_confirmation_advances_only_after_all_actions():
    state = _state()
    workflow = _confirmed_physical_workflow(state)
    controller = A10DPhaseAlignmentController(workflow, state)
    stage = WorkflowStage(
        "verify-post-physical-delay-measurements", "Post delay", (
            WorkflowAction("snapshot", "post.snapshot", "dsp_snapshot", "Confirm snapshot", "fp"),
            WorkflowAction("captures", "post.captures", "verification", "Confirm captures", "fresh"),
        ),
    )
    workflow.append_stages((stage,))
    with pytest.raises(RuntimeError, match="confirmation mismatch"):
        controller.confirm_current_stage(("snapshot",))
    assert controller.phase_optimization_unlocked is False
    controller.confirm_current_stage(("snapshot", "captures"))
    assert controller.phase_optimization_unlocked is True


def test_controller_rejects_non_front_stage_scope_before_optimizer(monkeypatch):
    state = _state()
    workflow = _confirmed_physical_workflow(state)
    controller = A10DPhaseAlignmentController(workflow, state)
    stage = WorkflowStage(
        "verify-post-physical-delay-measurements", "Post delay", (
            WorkflowAction("snapshot", "post.snapshot", "dsp_snapshot", "Confirm snapshot", "fp"),
        ),
    )
    workflow.append_stages((stage,))
    controller.confirm_current_stage(("snapshot",))

    def should_not_run(*args, **kwargs):
        pytest.fail("unsupported scope must be rejected before optimization")

    monkeypatch.setattr(
        "awave_phasealign.a10d_phase_alignment_controller.optimize_measured_system",
        should_not_run,
    )
    with pytest.raises(ValueError, match="only front_stage"):
        controller.optimize_phase(
            (), delay_candidates_ms=np.array([0.0]), alignment_scope="rear_pair_isolated",
        )


def test_controller_advances_unchanged_stage_without_reconfirmation():
    state = _state()
    workflow = _confirmed_physical_workflow(state)
    controller = A10DPhaseAlignmentController(workflow, state)
    confirmed_value = workflow.confirmed_snapshot.as_dict()[
        "alignment.physical_delay_measurements"
    ]
    workflow.append_stages((WorkflowStage(
        "unchanged-routing",
        "Unchanged routing",
        (
            WorkflowAction(
                "routing-already-set",
                "alignment.physical_delay_measurements",
                "routing",
                "This value is already confirmed",
                confirmed_value,
            ),
        ),
        auto_confirm_if_unchanged=True,
    ),))

    controller.confirm_current_stage(())

    assert workflow.is_complete
    assert workflow.journal[-1].stage_id == "unchanged-routing"
    assert workflow.journal[-1].acknowledgement == "already_confirmed"
    assert workflow.journal[-1].acknowledged_action_ids == ()


def test_controller_does_not_accept_new_acknowledgements_for_confirmed_stage():
    state = _state()
    workflow = _confirmed_physical_workflow(state)
    controller = A10DPhaseAlignmentController(workflow, state)
    confirmed_value = workflow.confirmed_snapshot.as_dict()[
        "alignment.physical_delay_measurements"
    ]
    workflow.append_stages((WorkflowStage(
        "unchanged-routing",
        "Unchanged routing",
        (
            WorkflowAction(
                "routing-already-set",
                "alignment.physical_delay_measurements",
                "routing",
                "This value is already confirmed",
                confirmed_value,
            ),
        ),
        auto_confirm_if_unchanged=True,
    ),))

    with pytest.raises(RuntimeError, match="already confirmed"):
        controller.confirm_current_stage(("routing-already-set",))
    assert not workflow.is_complete
