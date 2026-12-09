from types import SimpleNamespace

import pytest

from awave_phasealign.a10d_guided_plan import (
    A10DAlignmentPhase,
    build_a10d_alignment_sequence,
    build_dsp_adjustment_stage,
    build_rigid_front_subwoofer_adjustment_stage,
    build_rear_pair_adjustment_stage,
    build_front_alignment_followup_stages,
    build_group_routing_stage,
    build_final_rear_fill_routing_stage,
    build_individual_routing_stage,
    build_post_physical_delay_measurement_stage,
)
from awave_phasealign.guided_workflow import GuidedWorkflow
from awave_phasealign.physical_delay import PhysicalDelaySolution
from awave_phasealign.a10d_guided_plan import build_physical_delay_adjustment_stage
from awave_phasealign.a10d_dsp_state import A10DDSPState, A10DEmitterDSPState
from awave_phasealign.rigid_group_delay import RigidGroupDelayResult


def _baseline(*, user_confirmed=True):
    return A10DDSPState(
        tuple((index, A10DEmitterDSPState(0.0, 0, 0)) for index in range(7)),
        user_confirmed=user_confirmed,
    )



def _physical_workflow(state):
    delays = tuple(state.as_emitter_dict()[i].delay_ms for i in range(7))
    solution = PhysicalDelaySolution(
        target_delays_ms=delays,
        relative_arrival_ms=(0.0,) * 7,
        geometry_residual_ms=None,
        common_offset_ms=0.0,
        reference_emitter_index=1,
        participating_emitter_indices=tuple(range(7)),
        sound_speed_m_s=None,
        geometry_tolerance_ms=None,
        arrival_uncertainty_ms=(0.0,) * 7,
        measurement_count=3,
        method="microphone_arrival_median_with_repeatability_bound",
        source_dsp_state_fingerprint=state.fingerprint(),
    )
    stage = build_physical_delay_adjustment_stage(solution, state)
    workflow = GuidedWorkflow((stage,))
    workflow.confirm_current_stage(tuple(a.action_id for a in workflow.pending_actions))
    workflow.advance()
    return workflow


def _recommendations(*, optimized=True, phase_model_verified=False, source_dsp_state_fingerprint=None):
    channels = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    emitters = tuple(
        SimpleNamespace(
            channel_group=group,
            is_reference=(index == 1),
            optimized=(optimized if index != 1 else False),
            delay_ms=0.0,
            phase_rotation_deg=(0 if index == 1 else index * 6),
            polarity_inverted=(index % 2 == 0),
        )
        for index, group in enumerate(channels)
    )
    return SimpleNamespace(
        emitters=emitters,
        phase_model_verified=phase_model_verified,
        source_dsp_state_fingerprint=(
            _baseline().fingerprint()
            if source_dsp_state_fingerprint is None
            else source_dsp_state_fingerprint
        ),
    )


@pytest.mark.parametrize(
    ("emitter_index", "expected_input", "expected_outputs"),
    [
        (0, "left", {1, 2}),
        (1, "right", {2}),
        (2, "left", {2, 3}),
        (3, "left", {2, 4}),
        (4, "left", {2, 5}),
        (5, "left", {2, 6}),
        (6, "left", {2, 7, 8}),
    ],
)
def test_individual_routing_plan_matches_a10d_physical_route(
    emitter_index, expected_input, expected_outputs
):
    stage = build_individual_routing_stage(emitter_index)
    actions = {action.key: action for action in stage.actions}
    assert actions["routing.playback_input"].desired_value == expected_input
    enabled = {
        channel for channel in range(1, 9)
        if actions[f"routing.output_{channel}.enabled"].desired_value
    }
    assert enabled == expected_outputs
    assert actions["routing.reference_marker"].desired_value == "right_input_to_output_2"


@pytest.mark.parametrize(
    ("group_name", "expected_input", "expected_outputs"),
    [
        ("cdt_stereo", "both", {1, 2}),
        ("front_midbass_stereo", "left", {2, 3, 4}),
        ("rear_midbass_stereo", "left", {2, 5, 6}),
        ("subwoofer_plus_front_midbass", "left", {2, 3, 4, 7, 8}),
        ("front_midbass_plus_cdt", "both", {1, 2, 3, 4}),
    ],
)
def test_group_routing_plan_matches_summation_group_contract(
    group_name, expected_input, expected_outputs
):
    stage = build_group_routing_stage(group_name)
    actions = {action.key: action for action in stage.actions}
    assert actions["routing.playback_input"].desired_value == expected_input
    enabled = {
        channel for channel in range(1, 9)
        if actions[f"routing.output_{channel}.enabled"].desired_value
    }
    assert enabled == expected_outputs
    assert actions["routing.reference_marker"].desired_value == "right_input_to_output_2"


def test_routing_plan_rejects_unknown_emitter_or_group():
    with pytest.raises(ValueError):
        build_individual_routing_stage(7)
    with pytest.raises(ValueError):
        build_group_routing_stage("all_speakers_at_once")


def test_dsp_plan_requires_complete_user_confirmed_baseline_and_physical_stage():
    result = _recommendations()
    with pytest.raises(RuntimeError, match="not explicitly user-confirmed"):
        build_dsp_adjustment_stage(result, _baseline(user_confirmed=False), workflow=_physical_workflow(_baseline()))
    incomplete = A10DDSPState(((1, A10DEmitterDSPState(0.0, 0, 0)),), True)
    with pytest.raises(RuntimeError, match="incomplete"):
        build_dsp_adjustment_stage(result, incomplete, workflow=_physical_workflow(_baseline()))
    with pytest.raises(TypeError, match="confirmed physical-delay history"):
        build_dsp_adjustment_stage(result, _baseline(), workflow=None)


def test_dsp_plan_rejects_recommendations_measured_with_stale_dsp_state():
    baseline = _baseline()
    workflow = _physical_workflow(baseline)
    stale_items = list(baseline.emitters)
    stale_items[0] = (0, A10DEmitterDSPState(0.5, 0, 0))
    stale_state = A10DDSPState(tuple(stale_items), True)
    recommendations = _recommendations(
        source_dsp_state_fingerprint=stale_state.fingerprint(),
    )
    with pytest.raises(RuntimeError, match="measurements were not captured"):
        build_dsp_adjustment_stage(
            recommendations, baseline, workflow=workflow,
        )


def test_dsp_plan_rejects_stale_physical_delay_confirmation():
    baseline = _baseline()
    workflow = _physical_workflow(baseline)
    changed_items = list(baseline.emitters)
    changed_items[0] = (0, A10DEmitterDSPState(0.25, 0, 0))
    changed = A10DDSPState(tuple(changed_items), True)
    with pytest.raises(RuntimeError, match="no longer match"):
        build_dsp_adjustment_stage(
            _recommendations(), changed, workflow=workflow,
        )


def test_dsp_plan_preserves_physical_delays_and_applies_only_phase_controls():
    result = _recommendations()
    baseline_items = list(_baseline().emitters)
    baseline_items[0] = (0, A10DEmitterDSPState(4.25, 180, 0))
    baseline_items[2] = (2, A10DEmitterDSPState(6.25, 0, 6))
    baseline = A10DDSPState(tuple(baseline_items), True)
    stage = build_dsp_adjustment_stage(
        _recommendations(source_dsp_state_fingerprint=baseline.fingerprint()),
        baseline, workflow=_physical_workflow(baseline),
    )
    actions = {action.key: action for action in stage.actions}
    assert not any(key.endswith(".delay_ms") for key in actions)
    assert actions["dsp.output_1.polarity_deg"].desired_value == 0
    assert "dsp.output_1.phase_rotation_deg" not in actions
    assert actions["dsp.output_3.polarity_deg"].desired_value == 180
    assert actions["dsp.output_3.phase_rotation_deg"].desired_value == 18


def test_dsp_plan_maps_delay_polarity_and_rotation_to_each_physical_output():
    stage = build_dsp_adjustment_stage(_recommendations(), _baseline(), workflow=_physical_workflow(_baseline()))
    actions = {action.key: action for action in stage.actions}
    assert not any(key.endswith(".delay_ms") for key in actions)
    assert "dsp.output_2.phase_rotation_deg" not in actions
    assert actions["dsp.output_1.polarity_deg"].desired_value == 180
    assert "dsp.output_1.phase_rotation_deg" not in actions
    assert actions["dsp.output_7.phase_rotation_deg"].desired_value == 36
    assert actions["dsp.phase_model_acknowledgement"].category == "warning"


def test_dsp_plan_rejects_unoptimized_emitter_and_illegal_a10d_values():
    with pytest.raises(ValueError, match="valid alignment candidate"):
        build_dsp_adjustment_stage(_recommendations(optimized=False), _baseline(), workflow=_physical_workflow(_baseline()))

    invalid = _recommendations()
    bad = list(invalid.emitters)
    bad[0] = SimpleNamespace(
        channel_group=(1,), is_reference=False, optimized=True,
        delay_ms=15.1, phase_rotation_deg=0, polarity_inverted=False,
    )
    invalid.emitters = tuple(bad)
    with pytest.raises(ValueError, match="delay correction"):
        build_dsp_adjustment_stage(invalid, _baseline(), workflow=_physical_workflow(_baseline()))

    invalid = _recommendations()
    bad = list(invalid.emitters)
    bad[0] = SimpleNamespace(
        channel_group=(1,), is_reference=False, optimized=True,
        delay_ms=0.0, phase_rotation_deg=13, polarity_inverted=False,
    )
    invalid.emitters = tuple(bad)
    with pytest.raises(ValueError, match="Phase Rotation"):
        build_dsp_adjustment_stage(invalid, _baseline(), workflow=_physical_workflow(_baseline()))


def test_dsp_plan_surfaces_nonconvergence_and_preserves_360_degree_limit():
    result = _recommendations()
    result.converged = False
    stage = build_dsp_adjustment_stage(result, _baseline(), workflow=_physical_workflow(_baseline()))
    actions = {action.key: action for action in stage.actions}
    assert actions["dsp.optimizer_convergence_acknowledgement"].category == "warning"

    result = _recommendations()
    changed = list(result.emitters)
    changed[0] = SimpleNamespace(
        channel_group=(1,), is_reference=False, optimized=True,
        delay_ms=0.0, phase_rotation_deg=360, polarity_inverted=False,
    )
    result.emitters = tuple(changed)
    stage = build_dsp_adjustment_stage(result, _baseline(), workflow=_physical_workflow(_baseline()))
    actions = {action.key: action for action in stage.actions}
    # 360° is physically equivalent to 0°; composition uses canonical modulo-360 state.
    assert "dsp.output_1.phase_rotation_deg" not in actions


def test_dsp_plan_rejects_wrong_reference_assignment():
    result = _recommendations()
    changed = list(result.emitters)
    changed[0] = SimpleNamespace(
        channel_group=(1,), is_reference=True, optimized=True,
        delay_ms=1.0, phase_rotation_deg=0, polarity_inverted=False,
    )
    result.emitters = tuple(changed)
    with pytest.raises(ValueError, match="only the right CDT"):
        build_dsp_adjustment_stage(result, _baseline(), workflow=_physical_workflow(_baseline()))


def test_guided_workflow_diff_avoids_repeating_unchanged_dsp_routing_actions():
    stages = (
        build_individual_routing_stage(0),
        build_individual_routing_stage(1),
    )
    workflow = GuidedWorkflow(stages)
    workflow.confirm_current_stage(tuple(a.action_id for a in workflow.pending_actions))
    workflow.advance()
    pending_keys = {action.key for action in workflow.pending_actions}
    assert pending_keys == {
        "routing.playback_input",
        "routing.output_1.enabled",
        "routing.emitter_1.identity",
    }
    # The right-CDT reference path and output 2 state remain unchanged.
    assert "routing.reference_marker" not in pending_keys
    assert "routing.output_2.enabled" not in pending_keys


def test_acoustic_crossover_stage_records_existing_metadata_without_dsp_edit_commands():
    from awave_phasealign.acoustic_crossover import AcousticCrossoverConfig, AcousticFilter
    from awave_phasealign.a10d_guided_plan import build_acoustic_crossover_metadata_stage

    configurations = (
        AcousticCrossoverConfig(
            hpf=AcousticFilter(400, "Linkwitz-Riley", 24),
            lpf=None,
        ),
        AcousticCrossoverConfig(
            hpf=AcousticFilter(400, "Linkwitz-Riley", 24),
            lpf=None,
        ),
        AcousticCrossoverConfig(
            hpf=AcousticFilter(70, "Linkwitz-Riley", 24),
            lpf=AcousticFilter(400, "Linkwitz-Riley", 24),
        ),
        AcousticCrossoverConfig(
            hpf=AcousticFilter(70, "Linkwitz-Riley", 24),
            lpf=AcousticFilter(400, "Linkwitz-Riley", 24),
        ),
        AcousticCrossoverConfig(
            hpf=AcousticFilter(70, "Linkwitz-Riley", 24),
            lpf=AcousticFilter(400, "Linkwitz-Riley", 24),
        ),
        AcousticCrossoverConfig(
            hpf=AcousticFilter(70, "Linkwitz-Riley", 24),
            lpf=AcousticFilter(400, "Linkwitz-Riley", 24),
        ),
        AcousticCrossoverConfig(
            hpf=None,
            lpf=AcousticFilter(70, "Linkwitz-Riley", 24),
        ),
    )
    stage = build_acoustic_crossover_metadata_stage(configurations)
    import json

    assert len(stage.actions) == 1
    action = stage.actions[0]
    snapshot = json.loads(action.desired_value)
    assert len(snapshot) == 7
    assert snapshot[0]["hpf"] == {
        "filter_type": "Linkwitz-Riley", "frequency_hz": 400.0, "slope_db_oct": 24.0,
    }
    assert snapshot[0]["lpf"] == "OFF"
    assert snapshot[6]["hpf"] == "OFF"
    assert snapshot[6]["lpf"] == {
        "filter_type": "Linkwitz-Riley", "frequency_hz": 70.0, "slope_db_oct": 24.0,
    }
    assert action.key == "acoustic_crossover.baseline"
    assert action.category == "acoustic_crossover_metadata"
    assert "не команда" in action.instruction.lower()


def test_acoustic_crossover_stage_rejects_missing_or_untyped_emitter_metadata():
    from awave_phasealign.acoustic_crossover import AcousticCrossoverConfig
    from awave_phasealign.a10d_guided_plan import build_acoustic_crossover_metadata_stage

    with pytest.raises(ValueError, match="exactly seven"):
        build_acoustic_crossover_metadata_stage(())
    with pytest.raises(TypeError, match="AcousticCrossoverConfig"):
        build_acoustic_crossover_metadata_stage((AcousticCrossoverConfig(),) * 6 + (None,))


def test_default_a10d_measurement_workflow_has_canonical_order_and_unique_ids():
    from awave_phasealign.acoustic_crossover import AcousticCrossoverConfig
    from awave_phasealign.a10d_guided_plan import build_a10d_measurement_workflow_stages

    configurations = (AcousticCrossoverConfig(),) * 7
    stages = build_a10d_measurement_workflow_stages(configurations)
    assert len(stages) == 12
    assert stages[0].stage_id == "record-acoustic-crossover-baseline"
    assert [stage.stage_id for stage in stages[1:8]] == [
        f"route-individual-emitter-{index}" for index in range(7)
    ]
    assert [stage.stage_id for stage in stages[8:]] == [
        "route-group-cdt_stereo",
        "route-group-front_midbass_stereo",
        "route-group-front_midbass_plus_cdt",
        "route-group-subwoofer_plus_front_midbass",
    ]
    assert "route-group-rear_midbass_stereo" not in {stage.stage_id for stage in stages}
    assert len({stage.stage_id for stage in stages}) == len(stages)
    workflow = GuidedWorkflow(stages)
    assert workflow.current_stage.stage_id == stages[0].stage_id


def test_a10d_measurement_workflow_can_omit_group_stages_without_weakening_individual_routes():
    from awave_phasealign.acoustic_crossover import AcousticCrossoverConfig
    from awave_phasealign.a10d_guided_plan import build_a10d_measurement_workflow_stages

    stages = build_a10d_measurement_workflow_stages(
        (AcousticCrossoverConfig(),) * 7,
        include_group_measurements=False,
    )
    assert len(stages) == 8
    assert [stage.stage_id for stage in stages[1:]] == [
        f"route-individual-emitter-{index}" for index in range(7)
    ]


def test_public_package_exports_canonical_guided_plan_builders():
    from awave_phasealign import (
        build_acoustic_crossover_metadata_stage,
        build_a10d_measurement_workflow_stages,
        build_dsp_adjustment_stage,
        build_group_routing_stage,
        build_individual_routing_stage,
    )

    assert all(callable(item) for item in (
        build_acoustic_crossover_metadata_stage,
        build_a10d_measurement_workflow_stages,
        build_dsp_adjustment_stage,
        build_group_routing_stage,
        build_individual_routing_stage,
    ))


def test_front_stage_dsp_plan_skips_rear_outputs_and_marks_them_for_separate_stage():
    result = _recommendations()
    emitters = list(result.emitters)
    for index in (4, 5):
        emitters[index] = SimpleNamespace(
            channel_group=((5,) if index == 4 else (6,)),
            is_reference=False, optimized=False, delay_ms=0.0,
            phase_rotation_deg=0, polarity_inverted=False,
        )
    result = SimpleNamespace(**{**vars(result), "alignment_scope": "front_stage", "emitters": tuple(emitters)})
    stage = build_dsp_adjustment_stage(result, _baseline(), workflow=_physical_workflow(_baseline()))
    actions = {action.key: action for action in stage.actions}
    assert not any(key.endswith(".delay_ms") for key in actions)
    assert actions["optimizer.rear_emitters.front_stage_weight"].desired_value == 0.0


def test_front_stage_dsp_plan_rejects_rear_result_marked_as_optimized():
    result = _recommendations()
    emitters = list(result.emitters)
    emitters[4] = SimpleNamespace(**{**vars(emitters[4]), "optimized": True})
    result = SimpleNamespace(**{**vars(result), "alignment_scope": "front_stage", "emitters": tuple(emitters)})
    with pytest.raises(ValueError, match="rear emitters"):
        build_dsp_adjustment_stage(result, _baseline(), workflow=_physical_workflow(_baseline()))


def test_dsp_plan_rejects_common_delay_offset_after_physical_baseline():
    result = _recommendations()
    result = SimpleNamespace(**{**vars(result), "common_delay_offset_ms": 2.5})
    with pytest.raises(ValueError, match="cannot alter delays"):
        build_dsp_adjustment_stage(result, _baseline(), workflow=_physical_workflow(_baseline()))


def test_dsp_plan_composes_phase_corrections_without_moving_physical_delays():
    result = _recommendations()
    baseline_items = list(_baseline().emitters)
    baseline_items[0] = (0, A10DEmitterDSPState(3.0, 180, 30))
    baseline = A10DDSPState(tuple(baseline_items), True)
    result = SimpleNamespace(**{**vars(result), "source_dsp_state_fingerprint": baseline.fingerprint()})
    stage = build_dsp_adjustment_stage(result, baseline, workflow=_physical_workflow(baseline))
    actions = {action.key: action for action in stage.actions}
    assert "dsp.output_1.delay_ms" not in actions
    # Baseline net phase 210° plus correction net phase 180° = 30°.
    assert actions["dsp.output_1.polarity_deg"].desired_value == 0
    # Phase Rotation is already 30° in the baseline; only polarity changes. 
    assert "dsp.output_1.phase_rotation_deg" not in actions


def test_dsp_plan_preserves_physical_delay_near_a10d_limit():
    result = _recommendations()
    baseline_items = list(_baseline().emitters)
    baseline_items[0] = (0, A10DEmitterDSPState(12.0, 0, 0))
    baseline = A10DDSPState(tuple(baseline_items), True)
    result = SimpleNamespace(**{**vars(result), "source_dsp_state_fingerprint": baseline.fingerprint()})
    stage = build_dsp_adjustment_stage(result, baseline, workflow=_physical_workflow(baseline))
    assert "dsp.output_1.delay_ms" not in {a.key for a in stage.actions}


def test_dsp_plan_rejects_common_reference_delay_offset():
    result = _recommendations()
    emitters = list(result.emitters)
    emitters[1] = SimpleNamespace(
        channel_group=(2,), is_reference=True, optimized=False,
        delay_ms=2.5, phase_rotation_deg=0, polarity_inverted=False,
    )
    result = SimpleNamespace(**{
        **vars(result), "emitters": tuple(emitters),
        "common_delay_offset_ms": 2.5,
    })
    baseline_items = list(_baseline().emitters)
    baseline_items[1] = (1, A10DEmitterDSPState(4.0, 180, 36))
    baseline = A10DDSPState(tuple(baseline_items), True)
    result = SimpleNamespace(**{**vars(result), "source_dsp_state_fingerprint": baseline.fingerprint()})
    with pytest.raises(ValueError, match="cannot alter delays"):
        build_dsp_adjustment_stage(result, baseline, workflow=_physical_workflow(baseline))


def test_dsp_plan_rejects_common_offset_that_pushes_reference_over_fifteen_ms():
    result = _recommendations()
    emitters = list(result.emitters)
    emitters[1] = SimpleNamespace(
        channel_group=(2,), is_reference=True, optimized=False,
        delay_ms=2.5, phase_rotation_deg=0, polarity_inverted=False,
    )
    result = SimpleNamespace(**{
        **vars(result), "emitters": tuple(emitters),
        "common_delay_offset_ms": 2.5,
    })
    baseline_items = list(_baseline().emitters)
    baseline_items[1] = (1, A10DEmitterDSPState(13.0, 180, 36))
    baseline = A10DDSPState(tuple(baseline_items), True)
    result = SimpleNamespace(**{**vars(result), "source_dsp_state_fingerprint": baseline.fingerprint()})
    with pytest.raises(ValueError, match="cannot alter delays"):
        build_dsp_adjustment_stage(result, baseline, workflow=_physical_workflow(baseline))


def test_dsp_plan_rejects_reference_delay_inconsistent_with_common_offset():
    result = _recommendations()
    result = SimpleNamespace(**{
        **vars(result),
        "common_delay_offset_ms": 2.5,
    })
    with pytest.raises(ValueError, match="cannot alter delays"):
        build_dsp_adjustment_stage(result, _baseline(), workflow=_physical_workflow(_baseline()))

def _front_stage_recommendations():
    result = _recommendations()
    emitters = list(result.emitters)
    for index in (4, 5):
        emitters[index] = SimpleNamespace(
            channel_group=((5,) if index == 4 else (6,)),
            is_reference=False, optimized=False, delay_ms=0.0,
            phase_rotation_deg=0, polarity_inverted=False,
        )
    return SimpleNamespace(
        **{**vars(result), "alignment_scope": "front_stage", "emitters": tuple(emitters)}
    )


def test_front_alignment_followup_places_rear_fill_after_front_dsp_actions():
    stages = build_front_alignment_followup_stages(
        _front_stage_recommendations(), _baseline(), workflow=_physical_workflow(_baseline())
    )
    assert [stage.stage_id for stage in stages] == ["apply-alignment-recommendations"]
    front_keys = {action.key for action in stages[0].actions}
    assert "dsp.output_5.delay_ms" not in front_keys
    assert "dsp.output_6.phase_rotation_deg" not in front_keys


def test_front_alignment_followup_rejects_rear_fill_before_final_validation():
    with pytest.raises(ValueError, match="only after final front/subwoofer validation"):
        build_front_alignment_followup_stages(
            _front_stage_recommendations(), _baseline(),
            workflow=_physical_workflow(_baseline()), include_rear_fill=True,
        )


def test_front_alignment_followup_rejects_all_emitter_optimization_scope():
    with pytest.raises(ValueError, match="front_stage"):
        build_front_alignment_followup_stages(_recommendations(), _baseline(), workflow=_physical_workflow(_baseline()))



def test_dsp_plan_surfaces_continuous_reference_overlap_without_inventing_cutoff():
    result = _recommendations()
    for index, item in enumerate(result.emitters):
        item.reference_overlap_strength = (2e-5 if index == 0 else 0.8)
        item.overlap_bin_count = 80
        item.direct_reference_overlap_low_hz = 100.0 if index == 0 else None
        item.direct_reference_overlap_high_hz = 400.0 if index == 0 else None
        item.direct_reference_overlap_span_octaves = 2.0 if index == 0 else None
    stage = build_dsp_adjustment_stage(result, _baseline(), workflow=_physical_workflow(_baseline()))
    diagnostic = next(
        action for action in stage.actions
        if action.key == "dsp.reference_overlap_diagnostic_acknowledgement"
    )
    assert diagnostic.category == "diagnostic"
    assert "strength=2e-05" in diagnostic.instruction
    assert "direct_ref=100.0–400.0 Hz (2.00 oct)" in diagnostic.instruction
    assert "прямого overlap с правым CDT нет" in diagnostic.instruction
    assert "не является вероятностью достоверности" in diagnostic.instruction
    assert "не имеет универсального порога допуска" in diagnostic.instruction
    assert diagnostic.desired_value == "overlap_diagnostics_reviewed"


def test_dsp_plan_rejects_invalid_reference_overlap_diagnostic():
    result = _recommendations()
    for item in result.emitters:
        item.reference_overlap_strength = 0.5
        item.overlap_bin_count = 80
    result.emitters[0].reference_overlap_strength = float("nan")
    with pytest.raises(ValueError, match="overlap diagnostic"):
        build_dsp_adjustment_stage(result, _baseline(), workflow=_physical_workflow(_baseline()))


def test_dsp_plan_rejects_invalid_direct_reference_overlap_range():
    result = _recommendations()
    for item in result.emitters:
        item.reference_overlap_strength = 0.5
        item.overlap_bin_count = 80
        item.direct_reference_overlap_low_hz = None
        item.direct_reference_overlap_high_hz = None
        item.direct_reference_overlap_span_octaves = None
    result.emitters[0].direct_reference_overlap_low_hz = 400.0
    result.emitters[0].direct_reference_overlap_high_hz = 100.0
    result.emitters[0].direct_reference_overlap_span_octaves = 2.0
    with pytest.raises(ValueError, match="direct overlap diagnostic"):
        build_dsp_adjustment_stage(result, _baseline(), workflow=_physical_workflow(_baseline()))



def test_a10d_alignment_sequence_follows_front_to_sub_integration_order():
    phases = build_a10d_alignment_sequence()
    assert [phase.phase_id for phase in phases] == [
        "cdt-stereo-pair",
        "front-midbass-stereo-pair",
        "front-cdt-midbass-integration",
        "front-subwoofer-integration",
        "global-front-subwoofer-refinement",
    ]
    assert [phase.emitter_indices for phase in phases] == [
        (0, 1), (2, 3), (0, 1, 2, 3), (2, 3, 6),
        (0, 1, 2, 3, 6),
    ]
    assert phases[3].adjustable_delay_groups == ((0, 1, 2, 3), (6,))
    assert phases[3].reference_marker_moves_with_front is True
    assert phases[3].reference_emitter_index == 1
    assert phases[2].adjustable_delay_groups == ((0,), (2,), (3,))
    assert phases[2].reference_marker_moves_with_front is False
    assert [phase.kind for phase in phases] == [
        "stereo_pair", "stereo_pair", "system_group", "system_group",
        "global_front_system",
    ]
    assert all(phase.reference_emitter_index == 1 for phase in phases)
    assert all(phase.provisional for phase in phases[:-1])
    assert phases[-1].kind == "global_front_system"
    assert not phases[-1].provisional


def test_a10d_system_group_rejects_invalid_front_or_bass_objective():
    with pytest.raises(ValueError, match="system groups"):
        A10DAlignmentPhase("bad-front", "Bad front", "system_group", (0, 1, 2))
    with pytest.raises(ValueError, match="system groups"):
        A10DAlignmentPhase("bad-bass", "Bad bass", "system_group", (2, 3, 5))


def test_front_subwoofer_phase_moves_reference_only_with_rigid_front_block():
    phase = build_a10d_alignment_sequence()[3]
    assert phase.emitter_indices == (2, 3, 6)  # acoustic objective: R6 L/R + sub
    assert phase.adjustable_delay_groups == ((0, 1, 2, 3), (6,))
    assert phase.reference_marker_moves_with_front
    with pytest.raises(ValueError, match="complete front block"):
        A10DAlignmentPhase(
            "front-subwoofer-integration", "Bad front/sub", "system_group",
            (2, 3, 6), adjustable_delay_groups=((1, 2, 3), (6,)),
            reference_marker_moves_with_front=True,
        )


def test_reference_marker_cannot_be_adjusted_as_an_individual_emitter():
    with pytest.raises(ValueError, match="complete front block"):
        A10DAlignmentPhase(
            "other-phase", "Bad marker", "system_group", (0, 1, 2, 3),
            adjustable_delay_groups=((1,), (0,), (2,), (3,)),
        )


@pytest.mark.parametrize(
    ("kind", "indices", "provisional"),
    [
        ("stereo_pair", (0,), True),
        ("single_emitter", (5,), True),
        ("global_system", tuple(range(6)), False),
        ("global_front_system", (0, 1, 2, 3, 6), True),
        ("stereo_pair", (0, 1), False),
        ("global_system", tuple(range(7)), True),
    ],
)
def test_a10d_alignment_phase_rejects_inconsistent_scope(kind, indices, provisional):
    with pytest.raises(ValueError):
        A10DAlignmentPhase("invalid", "Invalid phase", kind, indices, provisional=provisional)



def test_rigid_front_subwoofer_stage_outputs_only_concrete_delay_values():
    result = RigidGroupDelayResult(
        front_block_shift_ms=0.0,
        subwoofer_shift_ms=0.0,
        delay_shifts_ms=(0.0,) * 7,
        target_delays_ms=(0.0,) * 7,
        objective_score=0.98,
        overlap_bin_count=40,
        evaluated_candidates=121,
        source_dsp_state_fingerprint=_baseline().fingerprint(),
        phase_repeatability_was_supplied=True,
    )
    stage = build_rigid_front_subwoofer_adjustment_stage(result, _baseline(), workflow=_physical_workflow(_baseline()))
    assert not any(action.category == "dsp" for action in stage.actions)
    assert any(action.key == "dsp.front_subwoofer.rigid_block_review" for action in stage.actions)


def test_rigid_front_subwoofer_stage_rejects_non_rigid_front_shifts():
    result = RigidGroupDelayResult(
        front_block_shift_ms=2.0,
        subwoofer_shift_ms=0.0,
        delay_shifts_ms=(2.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0),
        target_delays_ms=(2.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0),
        objective_score=0.98,
        overlap_bin_count=40,
        evaluated_candidates=121,
        source_dsp_state_fingerprint=_baseline().fingerprint(),
        phase_repeatability_was_supplied=True,
    )
    with pytest.raises(ValueError, match="identical rigid front-block shift"):
        build_rigid_front_subwoofer_adjustment_stage(result, _baseline(), workflow=_physical_workflow(_baseline()))



def test_rigid_front_subwoofer_stage_rejects_changed_dsp_baseline_after_optimization():
    changed_state = A10DDSPState(
        tuple(
            (index, A10DEmitterDSPState(0.5 if index == 6 else 0.0, 0, 0))
            for index in range(7)
        ),
        user_confirmed=True,
    )
    result = RigidGroupDelayResult(
        front_block_shift_ms=0.0,
        subwoofer_shift_ms=0.0,
        delay_shifts_ms=(0.0,) * 7,
        target_delays_ms=tuple(changed_state.as_emitter_dict()[i].delay_ms for i in range(7)),
        objective_score=0.98,
        overlap_bin_count=40,
        evaluated_candidates=121,
        source_dsp_state_fingerprint=_baseline().fingerprint(),
        phase_repeatability_was_supplied=True,
    )
    with pytest.raises(ValueError, match="different DSP baseline"):
        build_rigid_front_subwoofer_adjustment_stage(result, changed_state, workflow=_physical_workflow(changed_state))



def test_rear_pair_stage_emits_only_rear_outputs_and_preserves_confirmed_baseline():
    from awave_phasealign.rear_pair_delay import RearPairDelayResult
    baseline_items = list(_baseline().emitters)
    baseline_items[4] = (4, A10DEmitterDSPState(3.0, 0, 0))
    baseline_items[5] = (5, A10DEmitterDSPState(4.0, 180, 6))
    baseline = A10DDSPState(tuple(baseline_items), True)
    shifts = (0.0,) * 7
    targets = tuple(baseline.as_emitter_dict()[i].delay_ms + shifts[i] for i in range(7))
    result = RearPairDelayResult(
        delay_shifts_ms=shifts, target_delays_ms=targets,
        objective_score=0.97, overlap_bin_count=30, evaluated_candidates=25,
        source_dsp_state_fingerprint=baseline.fingerprint(),
        phase_repeatability_was_supplied=True,
    )
    stage = build_rear_pair_adjustment_stage(result, baseline, workflow=_physical_workflow(baseline))
    dsp = [a for a in stage.actions if a.category == "dsp"]
    assert dsp == []
    assert stage.provisional if hasattr(stage, "provisional") else True


def test_rear_pair_stage_rejects_stale_baseline_and_front_changes():
    from dataclasses import replace
    from awave_phasealign.rear_pair_delay import RearPairDelayResult
    baseline = _baseline()
    result = RearPairDelayResult(
        delay_shifts_ms=(0.0,) * 7,
        target_delays_ms=(0.0,) * 7,
        objective_score=0.9, overlap_bin_count=12, evaluated_candidates=9,
        source_dsp_state_fingerprint=baseline.fingerprint(),
        phase_repeatability_was_supplied=True,
    )
    changed_items = list(baseline.emitters)
    changed_items[4] = (4, A10DEmitterDSPState(0.25, 0, 0))
    changed_baseline = A10DDSPState(tuple(changed_items), True)
    with pytest.raises(ValueError, match="different DSP baseline"):
        build_rear_pair_adjustment_stage(result, changed_baseline, workflow=_physical_workflow(changed_baseline))
    bad = replace(result, delay_shifts_ms=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
                  target_delays_ms=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="locked"):
        build_rear_pair_adjustment_stage(bad, baseline, workflow=_physical_workflow(baseline))


def test_physical_delay_stage_emits_absolute_nonnegative_values_for_all_emitters():
    import numpy as np
    from awave_phasealign.a10d_dsp_state import A10DDSPState, A10DEmitterDSPState
    from awave_phasealign.physical_delay import derive_acoustic_delay_targets
    from awave_phasealign.a10d_guided_plan import build_physical_delay_adjustment_stage

    distances = np.array([0.80, 1.40, 1.10, 1.20, 1.50, 1.60, 1.80])
    arrivals = np.repeat((distances / 343.0 * 1000.0)[:, None], 3, axis=1)
    state = A10DDSPState(
        tuple((i, A10DEmitterDSPState(0.0, 0, 0)) for i in range(7)),
        user_confirmed=True,
    )
    solution = derive_acoustic_delay_targets(
        arrivals, np.zeros(7), max_relative_uncertainty_ms=0.01,
        source_dsp_state_fingerprint=state.fingerprint(),
    )
    stage = build_physical_delay_adjustment_stage(solution, state)
    delay_actions = [a for a in stage.actions if a.category == "dsp"]
    assert stage.stage_id == "apply-physical-arrival-delays"
    assert all(0.0 <= a.desired_value <= 15.0 for a in delay_actions)
    assert any(a.key == "dsp.output_1.delay_ms" for a in delay_actions)
    assert any(a.key == "dsp.output_2.delay_ms" for a in delay_actions)
    assert any(a.key == "dsp.output_7.delay_ms" for a in delay_actions)
    assert any(a.key == "dsp.output_8.delay_ms" for a in delay_actions)
    left = next(a.desired_value for a in delay_actions if a.key == "dsp.output_1.delay_ms")
    right = next(a.desired_value for a in delay_actions if a.key == "dsp.output_2.delay_ms")
    assert left > right


def test_physical_delay_calculation_rejects_partial_emitter_measurements():
    import numpy as np
    import pytest
    from awave_phasealign.physical_delay import derive_acoustic_delay_targets

    with pytest.raises(ValueError, match=r"shape \(7, N\)"):
        derive_acoustic_delay_targets(
            np.zeros((2, 3)), np.zeros(7), max_relative_uncertainty_ms=0.01,
        )



def test_rear_fill_group_route_is_deferred_until_confirmed_front_subwoofer_validation():
    from awave_phasealign.a10d_guided_plan import build_front_subwoofer_final_validation_stage

    state = _baseline()
    workflow = GuidedWorkflow((
        build_front_subwoofer_final_validation_stage(state),
    ))
    with pytest.raises(RuntimeError, match="not been user-confirmed"):
        build_final_rear_fill_routing_stage(state, workflow=workflow)
    workflow.confirm_current_stage(tuple(a.action_id for a in workflow.pending_actions))
    stage = build_final_rear_fill_routing_stage(state, workflow=workflow)
    assert stage.stage_id == "route-group-rear_midbass_stereo"
    actions = {action.key: action for action in stage.actions}
    assert actions["routing.playback_input"].desired_value == "left"
    assert actions["routing.output_5.enabled"].desired_value is True
    assert actions["routing.output_6.enabled"].desired_value is True
    assert actions["routing.output_1.enabled"].desired_value is False
    assert actions["routing.output_3.enabled"].desired_value is False
    assert actions["routing.output_4.enabled"].desired_value is False
    assert actions["routing.output_7.enabled"].desired_value is False
    assert actions["routing.output_8.enabled"].desired_value is False


def test_final_rear_fill_requires_confirmed_final_front_subwoofer_validation():
    from awave_phasealign.a10d_guided_plan import (
        build_final_rear_fill_stage,
        build_front_subwoofer_final_validation_stage,
    )
    state = _baseline()
    workflow = GuidedWorkflow((
        build_front_subwoofer_final_validation_stage(state),
    ))
    with pytest.raises(RuntimeError, match="not been user-confirmed"):
        build_final_rear_fill_stage(state, workflow=workflow)
    workflow.confirm_current_stage(tuple(a.action_id for a in workflow.pending_actions))
    stage = build_final_rear_fill_stage(state, workflow=workflow)
    assert stage.stage_id == "optional-rear-fill-after-global-alignment"


def test_final_rear_fill_rejects_stale_dsp_state_after_front_validation():
    from awave_phasealign.a10d_guided_plan import (
        build_final_rear_fill_stage,
        build_front_subwoofer_final_validation_stage,
    )
    state = _baseline()
    workflow = GuidedWorkflow((build_front_subwoofer_final_validation_stage(state),))
    workflow.confirm_current_stage(tuple(a.action_id for a in workflow.pending_actions))
    changed = A10DDSPState(
        tuple((i, A10DEmitterDSPState(0.5 if i == 2 else 0.0, 0, 0)) for i in range(7)),
        user_confirmed=True,
    )
    with pytest.raises(RuntimeError, match="latest confirmed DSP state"):
        build_final_rear_fill_stage(changed, workflow=workflow)



def _post_delay_test_sessions(state, *, repeatability=True, linearity=True):
    from awave_phasealign.summation_context import SummationMeasurementContext

    context = SummationMeasurementContext(
        system_context_fingerprint="system-context-v1",
        microphone_position_fingerprint="mic-position-v1",
        reference_path_fingerprint="reference-path-v1",
        timebase_reference_fingerprint="timebase-v1",
        dsp_state_fingerprint=state.fingerprint(),
        playback_level_reference_fingerprint="marker-level-v1",
        playback_level_dbfs=-36.0,
        signal_chain_fingerprint="signal-chain-v1",
        frequency_grid_fingerprint="frequency-grid-v1",
    )
    sessions = []
    for index, group in enumerate(((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))):
        session_context = f"emitter-context-{index}"
        report = SimpleNamespace(accepted=True, measurement_count=3)
        repeatability_result = SimpleNamespace(
            accepted=repeatability, report=report if repeatability else None,
        )
        low_repeatability = SimpleNamespace(accepted=True)
        high_repeatability = SimpleNamespace(accepted=True)
        linearity_validation = SimpleNamespace(
            accepted=linearity,
            status="accepted" if linearity else "rejected",
            context_fingerprint=session_context,
            reference_path_fingerprint=context.reference_path_fingerprint,
            comparison=SimpleNamespace(compared_bin_count=24),
            low_level_captures=(object(), object()),
            high_level_captures=(object(), object()),
            low_level_calibration=SimpleNamespace(accepted=True),
            high_level_calibration=SimpleNamespace(accepted=True),
            low_repeatability=low_repeatability,
            high_repeatability=high_repeatability,
        )
        sessions.append(SimpleNamespace(
            channel_group=group,
            summation_context=context,
            system_context_fingerprint=context.system_context_fingerprint,
            context_fingerprint=session_context,
            repeatability_result=repeatability_result,
            responses=(object(), object(), object()),
            completed_repeats=3,
            linearity_validation=linearity_validation,
        ))
    return sessions


def test_post_physical_delay_stage_requires_fresh_repeatable_sessions():
    state = _baseline()
    workflow = _physical_workflow(state)
    stage = build_post_physical_delay_measurement_stage(
        state, workflow=workflow, sessions=_post_delay_test_sessions(state),
    )
    assert stage.stage_id == "verify-post-physical-delay-measurements"


def test_post_physical_delay_stage_rejects_missing_or_failed_repeatability():
    state = _baseline()
    workflow = _physical_workflow(state)
    with pytest.raises(RuntimeError, match="FRF repeatability"):
        build_post_physical_delay_measurement_stage(
            state, workflow=workflow,
            sessions=_post_delay_test_sessions(state, repeatability=False),
        )


def test_post_physical_delay_stage_rejects_insufficient_repeat_count():
    state = _baseline()
    workflow = _physical_workflow(state)
    sessions = _post_delay_test_sessions(state)
    sessions[0].responses = (object(), object())
    sessions[0].completed_repeats = 2
    with pytest.raises(ValueError, match="at least three"):
        build_post_physical_delay_measurement_stage(state, workflow=workflow, sessions=sessions)


def test_post_physical_delay_stage_does_not_gate_phase_baseline_on_linearity():
    state = _baseline()
    workflow = _physical_workflow(state)
    sessions = _post_delay_test_sessions(state, linearity=False)
    stage = build_post_physical_delay_measurement_stage(
        state, workflow=workflow, sessions=sessions,
    )
    assert stage.stage_id == "verify-post-physical-delay-measurements"


def test_post_physical_delay_stage_rejects_mixed_system_contexts():
    state = _baseline()
    workflow = _physical_workflow(state)
    sessions = _post_delay_test_sessions(state)
    sessions[0].system_context_fingerprint = "different-system"
    with pytest.raises(RuntimeError, match="different system contexts|matching confirmed system context"):
        build_post_physical_delay_measurement_stage(state, workflow=workflow, sessions=sessions)


def test_post_physical_delay_stage_rejects_mismatched_summation_contexts():
    from dataclasses import replace

    state = _baseline()
    workflow = _physical_workflow(state)
    sessions = _post_delay_test_sessions(state)
    original = sessions[0].summation_context
    sessions[0].summation_context = replace(
        original, microphone_position_fingerprint="different-mic-position",
    )
    with pytest.raises(RuntimeError, match="identical summation measurement conditions"):
        build_post_physical_delay_measurement_stage(state, workflow=workflow, sessions=sessions)



def test_rew_dsp_adjustment_stage_uses_rew_baseline_without_physical_arrival_history():
    from awave_phasealign.a10d_guided_plan import build_rew_dsp_adjustment_stage

    baseline_items = tuple(
        (index, A10DEmitterDSPState(1.0, 0, 0)) for index in range(7)
    )
    baseline = A10DDSPState(baseline_items, user_confirmed=True)
    channels = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    emitters = tuple(
        SimpleNamespace(
            channel_group=group,
            is_reference=(index == 1),
            # CH2 remains the REW timing-reference identity, but its DSP
            # settings are adjustable whenever it participates in this stage.
            optimized=(index not in (4, 5, 6)),
            relative_delay_ms=(0.25 if index == 0 else 0.10 if index == 1 else 0.0),
            delay_ms=(1.25 if index == 0 else 1.10 if index == 1 else 1.0),
            phase_rotation_deg=(6 if index == 0 else 12 if index == 1 else 0),
            polarity_inverted=False,
        )
        for index, group in enumerate(channels)
    )
    recommendations = SimpleNamespace(
        emitters=emitters,
        source_dsp_state_fingerprint=baseline.fingerprint(),
        source_measurement_context_fingerprint="rew-context-123",
        alignment_scope="front_midbass", common_delay_offset_ms=0.0,
        phase_model_verified=False,
        converged=True,
    )

    # No GuidedWorkflow or physical-arrival measurement object is required.
    stage = build_rew_dsp_adjustment_stage(recommendations, baseline)
    actions = {action.key: action for action in stage.actions}
    assert stage.stage_id == "apply-rew-alignment-recommendations"
    assert actions["dsp.output_1.delay_ms"].desired_value == pytest.approx(1.25)
    assert actions["dsp.output_1.phase_rotation_deg"].desired_value == 6
    assert "alignment.rew_measurement_context_fingerprint" not in actions
    assert actions["dsp.phase_model_acknowledgement"].category == "warning"
    # CH2 is the REW timing reference, not a DSP-locked channel.
    assert actions["dsp.output_2.delay_ms"].desired_value == pytest.approx(1.10)
    assert actions["dsp.output_2.phase_rotation_deg"].desired_value == 12
    # The linked subwoofer remains one physical emitter and updates both outputs.
    assert "dsp.output_7.delay_ms" not in actions
    assert "dsp.output_8.delay_ms" not in actions


def test_rew_dsp_adjustment_stage_rejects_stale_baseline_and_wrong_reference():
    from awave_phasealign.a10d_guided_plan import build_rew_dsp_adjustment_stage

    baseline = _baseline()
    channels = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    emitters = tuple(
        SimpleNamespace(
            channel_group=group, is_reference=(index == 1),
            optimized=(index != 1), relative_delay_ms=0.0, delay_ms=0.0,
            phase_rotation_deg=0, polarity_inverted=False,
        )
        for index, group in enumerate(channels)
    )
    stale = SimpleNamespace(
        emitters=emitters,
        source_dsp_state_fingerprint="stale-baseline",
        source_measurement_context_fingerprint="rew-context",
        alignment_scope="all_emitters", common_delay_offset_ms=0.0,
    )
    with pytest.raises(RuntimeError, match="do not match"):
        build_rew_dsp_adjustment_stage(stale, baseline)

    wrong_reference = list(emitters)
    wrong_reference[0] = SimpleNamespace(
        channel_group=(1,), is_reference=True, optimized=True,
        delay_ms=0.0, phase_rotation_deg=0, polarity_inverted=False,
    )
    invalid = SimpleNamespace(
        emitters=tuple(wrong_reference),
        source_dsp_state_fingerprint=baseline.fingerprint(),
        source_measurement_context_fingerprint="rew-context",
        alignment_scope="all_emitters", common_delay_offset_ms=0.0,
    )
    with pytest.raises(ValueError, match="only CH2"):
        build_rew_dsp_adjustment_stage(invalid, baseline)


def test_rew_dsp_adjustment_stage_rejects_missing_context_and_invalid_a10d_values():
    from awave_phasealign.a10d_guided_plan import build_rew_dsp_adjustment_stage

    baseline = _baseline()
    channels = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    emitters = tuple(
        SimpleNamespace(
            channel_group=group, is_reference=(index == 1),
            optimized=(index != 1), delay_ms=0.0,
            phase_rotation_deg=0, polarity_inverted=False,
        )
        for index, group in enumerate(channels)
    )
    missing_context = SimpleNamespace(
        emitters=emitters,
        source_dsp_state_fingerprint=baseline.fingerprint(),
        source_measurement_context_fingerprint="",
        alignment_scope="all_emitters", common_delay_offset_ms=0.0,
    )
    with pytest.raises(ValueError, match="measurement-context"):
        build_rew_dsp_adjustment_stage(missing_context, baseline)

    invalid_emitters = list(emitters)
    invalid_emitters[0] = SimpleNamespace(
        channel_group=(1,), is_reference=False, optimized=True,
        relative_delay_ms=0.0, delay_ms=0.0, phase_rotation_deg=7, polarity_inverted=False,
    )
    invalid = SimpleNamespace(
        emitters=tuple(invalid_emitters),
        source_dsp_state_fingerprint=baseline.fingerprint(),
        source_measurement_context_fingerprint="rew-context",
        alignment_scope="all_emitters", common_delay_offset_ms=0.0,
    )
    with pytest.raises(ValueError, match="Phase Rotation"):
        build_rew_dsp_adjustment_stage(invalid, baseline)



def test_rew_dsp_adjustment_stage_rejects_changes_to_unoptimized_emitters():
    from awave_phasealign.a10d_guided_plan import build_rew_dsp_adjustment_stage

    baseline = _baseline()
    channels = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    emitters = tuple(
        SimpleNamespace(
            channel_group=group, is_reference=(index == 1),
            optimized=(index in (0, 1, 2, 3)),
            relative_delay_ms=0.0, delay_ms=0.0,
            phase_rotation_deg=(6 if index == 5 else 0),
            polarity_inverted=False,
        )
        for index, group in enumerate(channels)
    )
    recommendations = SimpleNamespace(
        emitters=emitters,
        source_dsp_state_fingerprint=baseline.fingerprint(),
        source_measurement_context_fingerprint="rew-context",
        alignment_scope="all_emitters", common_delay_offset_ms=0.0,
    )
    with pytest.raises(ValueError, match="unoptimized emitter 5"):
        build_rew_dsp_adjustment_stage(recommendations, baseline)


def test_rew_dsp_adjustment_stage_allows_only_common_offset_for_unoptimized_delay():
    from awave_phasealign.a10d_guided_plan import build_rew_dsp_adjustment_stage

    baseline = _baseline()
    channels = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    emitters = tuple(
        SimpleNamespace(
            channel_group=group, is_reference=(index == 1),
            optimized=(index in (0, 2, 3)),
            relative_delay_ms=0.0, delay_ms=0.5,
            phase_rotation_deg=0, polarity_inverted=False,
        )
        for index, group in enumerate(channels)
    )
    recommendations = SimpleNamespace(
        emitters=emitters,
        source_dsp_state_fingerprint=baseline.fingerprint(),
        source_measurement_context_fingerprint="rew-context",
        alignment_scope="front_midbass", common_delay_offset_ms=0.5,
    )
    stage = build_rew_dsp_adjustment_stage(recommendations, baseline)
    actions = [a for a in stage.actions if a.category == "dsp_recommendation"]
    assert len(actions) == 4
    assert {a.desired_value for a in actions} == {0.5}
    assert {a.key for a in actions} == {
        "dsp.output_1.delay_ms", "dsp.output_2.delay_ms",
        "dsp.output_3.delay_ms", "dsp.output_4.delay_ms",
    }



def test_rew_dsp_adjustment_stage_allows_optimized_reference_channel_changes():
    from awave_phasealign.a10d_guided_plan import build_rew_dsp_adjustment_stage
    baseline = _baseline()
    channels = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    emitters = tuple(
        SimpleNamespace(
            channel_group=group, is_reference=(index == 1),
            optimized=(index in (0, 1, 2, 3)),
            relative_delay_ms=(0.25 if index == 1 else 0.0),
            delay_ms=(0.25 if index == 1 else 0.0),
            phase_rotation_deg=(6 if index == 1 else 0),
            polarity_inverted=(index == 1),
        )
        for index, group in enumerate(channels)
    )
    recommendations = SimpleNamespace(
        emitters=emitters,
        source_dsp_state_fingerprint=baseline.fingerprint(),
        source_measurement_context_fingerprint="rew-context-reference-adjustable",
        alignment_scope="front_midbass", common_delay_offset_ms=0.0,
    )
    stage = build_rew_dsp_adjustment_stage(recommendations, baseline)
    actions = {action.key: action for action in stage.actions}
    assert actions["dsp.output_2.delay_ms"].desired_value == pytest.approx(0.25)
    assert actions["dsp.output_2.phase_rotation_deg"].desired_value == 6
    assert actions["dsp.output_2.polarity_deg"].desired_value == 180
