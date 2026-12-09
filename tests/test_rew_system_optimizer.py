from __future__ import annotations

import numpy as np
import pytest

from awave_phasealign.a10d_dsp_state import A10DDSPState, A10DEmitterDSPState
from awave_phasealign.rew_exchange import RewFrequencyResponse
from awave_phasealign.rew_system_optimizer import (
    RewSystemMeasurements,
    optimize_rew_system,
)


def _baseline(*, confirmed=True, delay_ms=0.0, polarity_deg=0, phase_rotation_deg=0):
    return A10DDSPState(
        tuple(
            (index, A10DEmitterDSPState(delay_ms, polarity_deg, phase_rotation_deg))
            for index in range(7)
        ),
        user_confirmed=confirmed,
    )


def _response(frequency, phase_deg, *, magnitude_db=72.0, title="REW export", level_kind="spl_db"):
    return RewFrequencyResponse(
        frequencies_hz=np.asarray(frequency, dtype=np.float64),
        magnitude_db=np.full(len(frequency), magnitude_db, dtype=np.float64),
        phase_deg=np.asarray(phase_deg, dtype=np.float64),
        level_kind=level_kind,
        title=title,
        metadata={},
    )


def _system(
    *, repeats=2, timing_confirmed=True, level_kind="spl_db", grid=None,
    dsp_state=None, baseline_phase_deg=0.0, emitter0_phase_offset_deg=0.0,
):
    frequency = np.geomspace(80.0, 800.0, 160) if grid is None else np.asarray(grid, dtype=np.float64)
    series = []
    for emitter_index in range(7):
        emitter_repeats = []
        for repeat_index in range(repeats):
            delay_ms = 0.35 if emitter_index == 0 else 0.0
            phase = -360.0 * frequency * (delay_ms / 1000.0)
            phase += baseline_phase_deg
            if emitter_index == 0:
                phase += emitter0_phase_offset_deg
            phase += (repeat_index - (repeats - 1) / 2.0) * 0.5
            emitter_repeats.append(_response(
                frequency, phase, title=f"CH{emitter_index + 1} repeat {repeat_index + 1}",
                level_kind=level_kind,
            ))
        series.append(tuple(emitter_repeats))
    return RewSystemMeasurements(
        emitter_series=tuple(series),
        common_context_fingerprint="rew-session-fixed-seat-right-cdt-baseline-v1",
        dsp_state=_baseline() if dsp_state is None else dsp_state,
        timing_reference_confirmed=timing_confirmed,
        level_scale_confirmed=True,
    )


def test_rew_system_import_requires_seven_emitters_and_shared_timing_reference():
    valid = _system()
    assert valid.repeat_counts == (2, 2, 2, 2, 2, 2, 2)
    assert valid.frequency_hz.shape == (160,)

    with pytest.raises(ValueError, match="exactly seven"):
        RewSystemMeasurements(
            emitter_series=valid.emitter_series[:-1],
            common_context_fingerprint="context",
            dsp_state=_baseline(),
            timing_reference_confirmed=True,
            level_scale_confirmed=True,
        )
    with pytest.raises(ValueError, match="right CDT"):
        _system(timing_confirmed=False)


def test_rew_system_import_rejects_missing_phase_and_uncalibrated_relative_levels():
    valid = _system()
    no_phase = RewFrequencyResponse(
        frequencies_hz=valid.frequency_hz,
        magnitude_db=np.full(len(valid.frequency_hz), 72.0),
        phase_deg=None,
        level_kind="spl_db",
        title="phase missing",
        metadata={},
    )
    bad_series = list(valid.emitter_series)
    bad_series[0] = (no_phase,)
    with pytest.raises(ValueError, match="without measured phase"):
        RewSystemMeasurements(
            tuple(bad_series), "context", _baseline(), True, True,
        )

    with pytest.raises(ValueError, match="relative-transfer"):
        _system(level_kind="relative_transfer_db")
    with pytest.raises(ValueError, match="fixed level scale"):
        valid = _system()
        RewSystemMeasurements(
            valid.emitter_series, "context", _baseline(), True, False,
        )


def test_rew_system_import_requires_complete_confirmed_dsp_baseline():
    with pytest.raises(RuntimeError, match="not explicitly user-confirmed"):
        RewSystemMeasurements(
            _system().emitter_series, "context", _baseline(confirmed=False), True, True,
        )


def test_rew_system_import_rejects_mismatched_frequency_grids_without_resampling():
    valid = _system()
    changed = valid.frequency_hz.copy()
    changed[-1] *= 1.001
    series = list(valid.emitter_series)
    series[6] = (_response(changed, np.zeros(len(changed))),)
    with pytest.raises(ValueError, match="different REW frequency grid"):
        RewSystemMeasurements(tuple(series), "context", _baseline(), True, True)


def test_optimizer_uses_rew_phase_to_find_relative_delay_and_preserves_dsp_provenance():
    measurements = _system(repeats=3)
    result = optimize_rew_system(
        measurements,
        delay_candidates_ms=np.arange(-0.5, 0.5001, 0.05),
        alignment_scope="all_emitters",
    )

    assert len(result.emitters) == 7
    assert result.reference_channel_group == (2,)
    assert result.emitters[1].is_reference
    assert result.emitters[0].relative_delay_ms == pytest.approx(-0.35, abs=0.051)
    assert result.emitters[0].delay_ms == pytest.approx(0.0, abs=0.051)
    assert result.common_delay_offset_ms == pytest.approx(0.35, abs=0.051)
    assert result.source_dsp_state_fingerprint == measurements.dsp_state.fingerprint()
    assert result.phase_repeatability_was_supplied is True
    assert result.coherence_was_supplied is False
    assert result.phase_model_verified is False


def test_rew_optimizer_uses_confirmed_current_delay_values_as_absolute_baseline():
    baseline = _baseline(delay_ms=3.0)
    measurements = _system(repeats=3, dsp_state=baseline)
    result = optimize_rew_system(
        measurements,
        delay_candidates_ms=np.arange(-0.5, 0.5001, 0.05),
        alignment_scope="all_emitters",
    )
    assert result.emitters[0].relative_delay_ms == pytest.approx(-0.35, abs=0.051)
    assert result.emitters[0].delay_ms == pytest.approx(2.65, abs=0.051)
    assert result.emitters[1].delay_ms == pytest.approx(3.0, abs=0.051)
    assert result.common_delay_offset_ms == pytest.approx(0.0)
    assert result.source_dsp_state_fingerprint == baseline.fingerprint()


def test_rew_optimizer_composes_phase_correction_with_absolute_dsp_baseline():
    baseline = _baseline(
        delay_ms=3.0, polarity_deg=180, phase_rotation_deg=30,
    )
    measurements = _system(
        repeats=3,
        dsp_state=baseline,
        baseline_phase_deg=210.0,
        emitter0_phase_offset_deg=-60.0,
    )
    result = optimize_rew_system(
        measurements,
        delay_candidates_ms=np.arange(-0.5, 0.5001, 0.05),
        alignment_scope="all_emitters",
    )

    # CH1 needs +60 degrees of additional net phase. Its absolute baseline
    # is 180-degree polarity + 30-degree rotation, so the target is 180 + 90.
    assert result.emitters[0].relative_delay_ms == pytest.approx(-0.35, abs=0.051)
    assert result.emitters[0].delay_ms == pytest.approx(2.65, abs=0.051)
    assert result.emitters[0].polarity_inverted is True
    assert result.emitters[1].polarity_inverted is True
    ch1_net = (result.emitters[0].phase_rotation_deg + 180) % 360
    ch2_net = (result.emitters[1].phase_rotation_deg + 180) % 360
    # The optimizer may choose a common phase origin; the physical relation
    # between CH1 and the right-CDT reference must still be approximately 60°.
    assert (ch1_net - ch2_net) % 360 == pytest.approx(60.0, abs=6.0)
    assert result.source_measurement_context_fingerprint == measurements.common_context_fingerprint


def test_rew_optimizer_preserves_baseline_polarity_when_changes_are_disabled():
    baseline = _baseline(
        delay_ms=3.0, polarity_deg=180, phase_rotation_deg=30,
    )
    measurements = _system(
        repeats=3,
        dsp_state=baseline,
        baseline_phase_deg=210.0,
        emitter0_phase_offset_deg=-60.0,
    )
    result = optimize_rew_system(
        measurements,
        delay_candidates_ms=np.arange(-0.5, 0.5001, 0.05),
        alignment_scope="all_emitters",
        allow_polarity_inversion=False,
    )
    assert result.emitters[0].polarity_inverted is True
    assert result.emitters[1].polarity_inverted is True
    ch1_net = (result.emitters[0].phase_rotation_deg + 180) % 360
    ch2_net = (result.emitters[1].phase_rotation_deg + 180) % 360
    assert (ch1_net - ch2_net) % 360 == pytest.approx(60.0, abs=6.0)


def test_optimizer_accepts_single_rew_export_without_claiming_repeatability():
    measurements = _system(repeats=1)
    result = optimize_rew_system(
        measurements,
        delay_candidates_ms=np.array([0.0]),
        alignment_scope="front_stage",
    )
    assert result.phase_repeatability_was_supplied is False



def test_rew_optimizer_preserves_explicit_360_degree_baseline_when_no_phase_correction():
    baseline = _baseline(
        delay_ms=3.0, polarity_deg=0, phase_rotation_deg=360,
    )
    measurements = _system(repeats=3, dsp_state=baseline)
    result = optimize_rew_system(
        measurements,
        delay_candidates_ms=np.array([0.0]),
        alignment_scope="front_midbass",
    )
    # CH2 remains the REW timing-reference identity, but is DSP-optimizable.
    # This fixture produces zero phase correction, so preserve its exact
    # control position rather than canonicalizing 360 degrees to 0 degrees.
    assert result.emitters[1].phase_rotation_deg == 360
    assert result.emitters[1].polarity_inverted is False
    for index in (2, 3, 4, 5, 6):
        assert result.emitters[index].phase_rotation_deg == 360
        assert result.emitters[index].polarity_inverted is False



def test_rew_optimizer_can_enable_dsp_optimization_of_right_cdt_reference():
    measurements = _system(repeats=3)
    result = optimize_rew_system(
        measurements,
        delay_candidates_ms=np.arange(-0.5, 0.5001, 0.05),
        alignment_scope="front_stage",
    )
    assert result.emitters[1].is_reference is True
    assert result.emitters[1].optimized is True



def test_front_subwoofer_stage_moves_front_as_one_rigid_group():
    measurements = _system(repeats=3)
    result = optimize_rew_system(
        measurements,
        delay_candidates_ms=np.arange(-0.5, 0.5001, 0.05),
        alignment_scope="front_stage",
    )
    front = result.emitters[:4]
    assert len({round(item.relative_delay_ms, 10) for item in front}) == 1
    assert len({item.phase_rotation_deg for item in front}) == 1
    assert len({item.polarity_inverted for item in front}) == 1


def test_rigid_group_members_without_own_overlap_are_marked_as_group_adjusted():
    measurements = _system(repeats=3)
    series = list(measurements.emitter_series)
    silent = tuple(
        _response(
            measurements.frequency_hz,
            item.phase_deg,
            magnitude_db=-7000.0,
            title=f"silent {item.title}",
        )
        for item in series[0]
    )
    series[0] = silent
    measurements = RewSystemMeasurements(
        tuple(series),
        measurements.common_context_fingerprint,
        measurements.dsp_state,
        True,
        True,
    )
    result = optimize_rew_system(
        measurements,
        delay_candidates_ms=np.arange(-0.5, 0.5001, 0.05),
        alignment_scope="front_stage",
    )
    # CH1 has no usable bins of its own, but it follows the locked front group.
    assert result.emitters[0].overlap_bin_count == 0
    assert result.emitters[0].optimized is True
    assert result.emitters[0].relative_delay_ms == result.emitters[1].relative_delay_ms


def test_rew_optimizer_supports_both_approved_ch2_optimization_stages():
    measurements = _system(repeats=3)
    for scope in ("front_midbass", "front_stage"):
        result = optimize_rew_system(
            measurements,
            delay_candidates_ms=np.arange(-0.5, 0.5001, 0.05),
            alignment_scope=scope,
        )
        assert result.alignment_scope == scope
        assert result.emitters[1].is_reference is True
        assert result.emitters[1].optimized is True


def test_front_stage_optimizer_does_not_shift_excluded_rear_delay_baseline():
    baseline_items = list(_baseline().emitters)
    baseline_items[4] = (4, A10DEmitterDSPState(15.0, 0, 0))
    baseline_items[5] = (5, A10DEmitterDSPState(14.5, 0, 0))
    baseline = A10DDSPState(tuple(baseline_items), user_confirmed=True)
    measurements = _system(repeats=3, dsp_state=baseline)
    result = optimize_rew_system(
        measurements,
        delay_candidates_ms=np.arange(-0.5, 0.5001, 0.05),
        alignment_scope="front_stage",
    )
    assert result.emitters[4].delay_ms == 15.0
    assert result.emitters[5].delay_ms == 14.5
    assert result.emitters[4].relative_delay_ms == 0.0
    assert result.emitters[5].relative_delay_ms == 0.0


def test_front_stage_rew_dsp_plan_includes_ch2_and_rigid_front_delay_targets():
    from dataclasses import replace
    from awave_phasealign.a10d_guided_plan import build_rew_dsp_adjustment_stage

    baseline = _baseline(delay_ms=5.0)
    result = optimize_rew_system(
        _system(repeats=3, dsp_state=baseline),
        delay_candidates_ms=np.arange(-0.5, 0.5001, 0.05),
        alignment_scope="front_stage",
    )
    # A deterministic candidate: move the complete front by +0.2 ms and
    # the subwoofer by +0.1 ms. The reference CH2 follows the front group.
    updated = []
    for index, item in enumerate(result.emitters):
        shift = 0.2 if index < 4 else (0.1 if index == 6 else 0.0)
        updated.append(replace(
            item,
            relative_delay_ms=shift,
            delay_ms=baseline.as_emitter_dict()[index].delay_ms + shift,
        ))
    result = replace(result, emitters=tuple(updated), common_delay_offset_ms=0.0)
    stage = build_rew_dsp_adjustment_stage(result, baseline)
    actions = {action.key: action for action in stage.actions}
    for channel in (1, 2, 3, 4):
        assert actions[f"dsp.output_{channel}.delay_ms"].desired_value == pytest.approx(5.2)
    assert actions["dsp.output_7.delay_ms"].desired_value == pytest.approx(5.1)
    assert actions["dsp.output_8.delay_ms"].desired_value == pytest.approx(5.1)
    assert not any(key.startswith("dsp.output_5.") or key.startswith("dsp.output_6.") for key in actions)


def test_front_midbass_rew_dsp_plan_allows_independent_ch2_target():
    from dataclasses import replace
    from awave_phasealign.a10d_guided_plan import build_rew_dsp_adjustment_stage

    baseline = _baseline(delay_ms=5.0)
    result = optimize_rew_system(
        _system(repeats=3, dsp_state=baseline),
        delay_candidates_ms=np.arange(-0.5, 0.5001, 0.05),
        alignment_scope="front_midbass",
    )
    updated = list(result.emitters)
    updated[1] = replace(
        updated[1], relative_delay_ms=0.25, delay_ms=5.25,
    )
    result = replace(result, emitters=tuple(updated), common_delay_offset_ms=0.0)
    stage = build_rew_dsp_adjustment_stage(result, baseline)
    actions = {action.key: action for action in stage.actions}
    assert actions["dsp.output_2.delay_ms"].desired_value == pytest.approx(5.25)
    assert not any(key.startswith("dsp.output_5.") or key.startswith("dsp.output_6.") or key.startswith("dsp.output_7.") for key in actions)


def test_rew_dsp_plan_rejects_front_group_member_with_independent_delay():
    from dataclasses import replace
    from awave_phasealign.a10d_guided_plan import build_rew_dsp_adjustment_stage

    baseline = _baseline(delay_ms=5.0)
    result = optimize_rew_system(
        _system(repeats=3, dsp_state=baseline),
        delay_candidates_ms=np.arange(-0.5, 0.5001, 0.05),
        alignment_scope="front_stage",
    )
    updated = list(result.emitters)
    updated[1] = replace(updated[1], relative_delay_ms=0.1, delay_ms=5.1)
    result = replace(result, emitters=tuple(updated), common_delay_offset_ms=0.0)
    with pytest.raises(ValueError, match="one common delay change"):
        build_rew_dsp_adjustment_stage(result, baseline)



def test_rew_dsp_plan_lists_unchanged_parameters_and_excluded_channels_without_math():
    from awave_phasealign.a10d_guided_plan import build_rew_dsp_adjustment_stage

    baseline = _baseline()
    result = optimize_rew_system(
        _system(repeats=3, dsp_state=baseline),
        delay_candidates_ms=np.array([0.0]),
        alignment_scope="front_stage",
    )
    stage = build_rew_dsp_adjustment_stage(result, baseline)
    summary = next(action for action in stage.actions if action.key == "dsp.unchanged_settings_summary")
    assert "CH5–CH6 (тыловые Tonemix): настройки не менять" in summary.instruction
    assert "CH1 Delay: оставить 0 ms" in summary.instruction
    assert "reference_overlap_strength" not in summary.instruction
    assert "objective" not in summary.instruction
    assert "complex" not in summary.instruction



def test_rew_dsp_plan_warns_that_a10d_delay_step_is_not_verified():
    from awave_phasealign.a10d_guided_plan import build_rew_dsp_adjustment_stage

    baseline = _baseline()
    result = optimize_rew_system(
        _system(repeats=3, dsp_state=baseline),
        delay_candidates_ms=np.array([0.0]),
        alignment_scope="front_stage",
    )
    stage = build_rew_dsp_adjustment_stage(result, baseline)
    warning = next(action for action in stage.actions if action.key == "dsp.delay_resolution_acknowledgement")
    assert warning.category == "warning"
    assert "шаг регулировки delay" in warning.instruction.lower()
    assert "Не округляйте" in warning.instruction
