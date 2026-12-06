import pytest

from awave_phasealign.a10d_dsp_state import A10DDSPState, A10DEmitterDSPState
from awave_phasealign.a10d_guided_plan import build_rear_fill_guidance_stage
from awave_phasealign.guided_workflow import GuidedWorkflow
from awave_phasealign.rear_fill import DEFAULT_REAR_FILL_POLICY, RearFillPolicy


def confirmed_state(delays):
    return A10DDSPState(
        tuple((i, A10DEmitterDSPState(delays[i], 0, 0)) for i in range(7)),
        user_confirmed=True,
    )


def test_default_rear_fill_policy_is_conservative_and_excluded_from_front_objective():
    policy = DEFAULT_REAR_FILL_POLICY
    assert policy.default_state_during_front_alignment == "muted"
    assert policy.initial_attenuation_db == 15.0
    assert (policy.minimum_attenuation_db, policy.maximum_attenuation_db) == (10.0, 20.0)
    assert policy.initial_additional_delay_ms == 3.0
    assert policy.front_stage_optimizer_weight == 0.0
    assert policy.high_frequency_content == "assess_before_reduction"
    assert policy.requires_driver_seat_listening_check


def test_rear_fill_uses_shared_non_geometric_three_ms_offset_and_exact_dsp_values():
    state = confirmed_state([1.0, 0.0, 2.0, 2.5, 4.0, 5.0, 3.0])
    stage = build_rear_fill_guidance_stage(current_state=state)
    assert stage.stage_id == "optional-rear-fill-after-global-alignment"
    actions = {action.key: action for action in stage.actions}
    for output, base in ((5, 4.0), (6, 5.0)):
        assert actions[f"dsp.output_{output}.enabled_during_front_alignment"].desired_value is False
        assert actions[f"rear_fill.output_{output}.target_relative_spl_db"].desired_value == -15.0
        assert actions[f"rear_fill.output_{output}.high_frequency_assessment"].desired_value == "measure_before_any_high_frequency_reduction"
        assert actions[f"dsp.output_{output}.delay_ms"].desired_value == base + 3.0
        assert "негеометрическая" in actions[f"dsp.output_{output}.delay_ms"].instruction
    assert actions["rear_fill.shared_additional_delay_ms"].desired_value == 3.0
    assert actions["optimizer.rear_emitters.front_stage_weight"].desired_value == 0.0
    for output in (1, 2, 3, 4, 7, 8):
        assert f"dsp.output_{output}.delay_ms" not in actions


def test_rear_fill_shared_delay_is_clamped_to_common_a10d_headroom():
    state = confirmed_state([0.0, 0.0, 0.0, 0.0, 13.5, 14.2, 2.0])
    stage = build_rear_fill_guidance_stage(current_state=state)
    actions = {action.key: action for action in stage.actions}
    assert actions["rear_fill.shared_additional_delay_ms"].desired_value == pytest.approx(0.8)
    assert actions["dsp.output_5.delay_ms"].desired_value == pytest.approx(14.3)
    assert actions["dsp.output_6.delay_ms"].desired_value == pytest.approx(15.0)
    assert "ограничено доступным запасом" in actions["rear_fill.shared_additional_delay_ms"].instruction


def test_rear_fill_stage_can_be_confirmed_through_guided_workflow():
    stage = build_rear_fill_guidance_stage(current_state=confirmed_state([0.0] * 7))
    workflow = GuidedWorkflow((stage,))
    workflow.confirm_current_stage(tuple(action.action_id for action in workflow.pending_actions))
    assert workflow.current_stage_confirmed
    assert workflow.confirmed_snapshot.as_dict()["rear_fill.shared_additional_delay_ms"] == 3.0


def test_rear_fill_policy_rejects_front_optimizer_weight_and_invalid_values():
    with pytest.raises(ValueError, match="must not contribute"):
        RearFillPolicy(front_stage_optimizer_weight=1.0)
    with pytest.raises(ValueError, match="attenuation range"):
        RearFillPolicy(initial_attenuation_db=25.0)
    with pytest.raises(ValueError, match="0..3 ms"):
        RearFillPolicy(initial_additional_delay_ms=3.1)
    with pytest.raises(ValueError, match="must be muted"):
        RearFillPolicy(default_state_during_front_alignment="enabled")


def test_rear_fill_builder_requires_confirmed_complete_state():
    with pytest.raises(RuntimeError, match="not explicitly user-confirmed"):
        build_rear_fill_guidance_stage(current_state=A10DDSPState())
    with pytest.raises(TypeError, match="RearFillPolicy"):
        build_rear_fill_guidance_stage(None, current_state=confirmed_state([0.0] * 7))
