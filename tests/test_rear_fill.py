import pytest

from awave_phasealign.a10d_guided_plan import build_rear_fill_guidance_stage
from awave_phasealign.guided_workflow import GuidedWorkflow
from awave_phasealign.rear_fill import DEFAULT_REAR_FILL_POLICY, RearFillPolicy


def test_default_rear_fill_policy_is_conservative_and_excluded_from_front_objective():
    policy = DEFAULT_REAR_FILL_POLICY
    assert policy.default_state_during_front_alignment == "muted"
    assert policy.initial_attenuation_db == 15.0
    assert (policy.minimum_attenuation_db, policy.maximum_attenuation_db) == (10.0, 20.0)
    assert policy.front_stage_optimizer_weight == 0.0
    assert policy.high_frequency_content == "assess_before_reduction"
    assert policy.requires_driver_seat_listening_check


def test_rear_fill_guidance_is_a_separate_post_front_stage():
    stage = build_rear_fill_guidance_stage()
    assert stage.stage_id == "optional-rear-fill-after-front-alignment"
    actions = {action.key: action for action in stage.actions}
    for output in (5, 6):
        assert actions[f"dsp.output_{output}.enabled_during_front_alignment"].desired_value is False
        assert actions[f"rear_fill.output_{output}.target_relative_spl_db"].desired_value == -15.0
        assert actions[f"rear_fill.output_{output}.high_frequency_assessment"].desired_value == (
            "measure_before_any_high_frequency_reduction"
        )
        assert actions[f"rear_fill.output_{output}.delay_assessment"].desired_value == (
            "measurement_and_listening_required"
        )
    assert actions["optimizer.rear_emitters.front_stage_weight"].desired_value == 0.0
    assert "15 мс" not in actions["rear_fill.output_5.delay_assessment"].instruction
    assert "не задаётся заранее" in actions["rear_fill.output_5.delay_assessment"].instruction


def test_rear_fill_stage_can_be_confirmed_through_guided_workflow():
    stage = build_rear_fill_guidance_stage()
    workflow = GuidedWorkflow((stage,))
    workflow.confirm_current_stage(tuple(action.action_id for action in workflow.pending_actions))
    assert workflow.current_stage_confirmed
    assert workflow.confirmed_snapshot.as_dict()["rear_fill.output_5.target_relative_spl_db"] == -15.0


def test_rear_fill_policy_rejects_front_optimizer_weight_and_invalid_attenuation():
    with pytest.raises(ValueError, match="must not contribute"):
        RearFillPolicy(front_stage_optimizer_weight=1.0)
    with pytest.raises(ValueError, match="attenuation range"):
        RearFillPolicy(initial_attenuation_db=25.0)
    with pytest.raises(ValueError, match="must be muted"):
        RearFillPolicy(default_state_during_front_alignment="enabled")


def test_rear_fill_builder_rejects_non_policy_input():
    with pytest.raises(TypeError, match="RearFillPolicy"):
        build_rear_fill_guidance_stage(None)
