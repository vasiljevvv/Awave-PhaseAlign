import numpy as np
import pytest

from awave_phasealign.global_optimizer import (
    A10D_EMITTER_CHANNEL_GROUPS,
    optimize_system_alignment,
)


def _synthetic_system():
    frequencies = np.linspace(100.0, 1_500.0, 100)
    relative_delays = np.array([-1.0, 0.0, 1.0, 0.5, 2.0, -0.5, 1.5])
    net_phases = np.array([30, 0, 60, 120, 240, 300, 180])
    amplitudes = np.array([1.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    responses = np.array([
        amplitudes[index]
        * np.exp(2j * np.pi * frequencies * relative_delays[index] / 1000.0)
        * np.exp(-1j * np.deg2rad(net_phases[index]))
        for index in range(7)
    ])
    active = np.ones(responses.shape, dtype=bool)
    return frequencies, responses, active, relative_delays, net_phases


def test_joint_optimizer_aligns_all_seven_physical_emitters():
    frequencies, responses, active, expected_delays, expected_phases = _synthetic_system()
    result = optimize_system_alignment(
        frequencies,
        responses,
        active_masks=active,
        delay_candidates_ms=np.arange(-1.0, 2.01, 0.5),
    )
    assert tuple(item.channel_group for item in result.emitters) == A10D_EMITTER_CHANNEL_GROUPS
    assert all(item.optimized for index, item in enumerate(result.emitters) if index != 1)
    assert result.emitters[1].is_reference
    assert result.emitters[1].optimized  # REW reference identity does not lock DSP controls.
    assert all(not item.is_reference for index, item in enumerate(result.emitters) if index != 1)
    assert all(item.overlap_bin_count == 100 for item in result.emitters)
    # The reference amplitude is 10x each other emitter, so the normalized
    # level-sensitive pair score is 2*10*1/(10**2 + 1**2) = 20/101.
    assert result.emitters[1].reference_overlap_strength == pytest.approx(1.0)
    assert all(
        item.reference_overlap_strength == pytest.approx(20.0 / 101.0)
        for index, item in enumerate(result.emitters) if index != 1
    )
    assert np.allclose(
        [item.relative_delay_ms for item in result.emitters],
        expected_delays,
        atol=1e-10,
    )
    assert np.allclose(
        [item.delay_ms for item in result.emitters],
        expected_delays + 1.0,
        atol=1e-10,
    )
    actual_net_phases = np.array([
        (item.phase_rotation_deg + (180 if item.polarity_inverted else 0)) % 360
        for item in result.emitters
    ])
    expected_relative_phases = (expected_phases - expected_phases[1]) % 360
    actual_relative_phases = (actual_net_phases - actual_net_phases[1]) % 360
    # A common phase rotation of every emitter is acoustically unobservable.
    # Compare relative settings against the right-CDT timing reference.
    assert np.array_equal(actual_relative_phases, expected_relative_phases)
    assert result.emitters[1].delay_ms == pytest.approx(1.0)
    # The optimizer has no physically privileged absolute phase origin:
    # the reference emitter is eligible for a common phase/polarity choice.
    assert result.emitters[1].optimized
    assert 0 <= result.emitters[1].phase_rotation_deg <= 360
    assert result.emitters[1].phase_rotation_deg % 6 == 0
    assert isinstance(result.emitters[1].polarity_inverted, bool)
    assert result.common_delay_offset_ms == pytest.approx(1.0)
    assert result.score > 0.999999
    assert result.converged
    assert result.phase_model_verified is False
    assert not result.coherence_was_supplied
    assert result.optimization_method == "bidirectional_coordinate_descent_local_candidate"



def test_optimizer_soft_weights_measured_overlap_without_nominal_crossover_cutoffs():
    frequencies = np.linspace(100.0, 1_000.0, 40)
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    responses[1] = 1.0  # right-CDT REW timing-reference measurement
    target = np.ones(len(frequencies), dtype=np.complex128)
    target[:20] *= 1e-3  # weak measured contribution in the lower half
    target[20:] *= -1.0  # strong contribution is 180 degrees out of phase
    responses[0] = target
    active = np.zeros(responses.shape, dtype=bool)
    active[[0, 1], :] = True

    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([0.0]),
    )

    target_result = result.emitters[0]
    net_phase = (
        target_result.phase_rotation_deg
        + (180 if target_result.polarity_inverted else 0)
    ) % 360
    # The strong measured overlap dominates the phase decision. All valid
    # bins remain available; the weak region is down-weighted, not hard-cut.
    assert result.overlap_bin_count == len(frequencies)
    reference = result.emitters[1]
    reference_net_phase = (
        reference.phase_rotation_deg + (180 if reference.polarity_inverted else 0)
    ) % 360
    assert (net_phase - reference_net_phase) % 360 == 180




def test_optimizer_handles_smooth_acoustic_rolloffs_and_reflections_deterministically():
    frequencies = np.linspace(20.0, 2_000.0, 240)

    def low_pass(fc, order=4):
        return 1.0 / np.sqrt(1.0 + (frequencies / fc) ** (2 * order))

    def high_pass(fc, order=4):
        return 1.0 / np.sqrt(1.0 + (fc / frequencies) ** (2 * order))

    # These are smooth acoustic response envelopes, not optimizer cutoffs.
    envelopes = np.array([
        high_pass(400.0),
        high_pass(400.0),
        high_pass(70.0) * low_pass(450.0),
        high_pass(70.0) * low_pass(450.0),
        high_pass(75.0) * low_pass(380.0),
        high_pass(75.0) * low_pass(380.0),
        low_pass(90.0),
    ])
    injected_delays_ms = np.array([-1.0, 0.0, 1.5, -0.5, 2.0, -2.0, 2.5])
    injected_phases_deg = np.array([30.0, 0.0, 60.0, 90.0, 120.0, 150.0, 180.0])
    responses = np.empty((7, len(frequencies)), dtype=np.complex128)

    for emitter in range(7):
        direct = np.exp(
            2j * np.pi * frequencies * injected_delays_ms[emitter] / 1000.0
        ) * np.exp(-1j * np.deg2rad(injected_phases_deg[emitter]))
        reflection_delay_s = 0.0018 + emitter * 0.00011
        reflection = (
            1.0
            + 0.16 * np.exp(0.35j)
            * np.exp(-2j * np.pi * frequencies * reflection_delay_s)
        )
        responses[emitter] = envelopes[emitter] * direct * reflection

    valid = np.ones(responses.shape, dtype=bool)
    delay_grid = np.arange(-3.0, 3.01, 0.5)
    first = optimize_system_alignment(
        frequencies, responses, active_masks=valid,
        delay_candidates_ms=delay_grid, max_iterations=30,
    )
    second = optimize_system_alignment(
        frequencies, responses, active_masks=valid,
        delay_candidates_ms=delay_grid, max_iterations=30,
    )

    baseline = (
        np.sum(np.square(np.abs(np.sum(responses, axis=0))))
        / np.sum(np.square(np.sum(np.abs(responses), axis=0)))
    )
    assert first.score > baseline
    assert first.score == pytest.approx(second.score, abs=1e-14)
    assert first.overlap_bin_count == len(frequencies)
    assert first.converged
    assert all(item.phase_rotation_deg % 6 == 0 for item in first.emitters)
    assert all(0.0 <= item.delay_ms <= 15.0 for item in first.emitters)

    # Every proposed control is phase/time-only: applying it cannot alter
    # the measured magnitude response that REW has already established.
    for index, item in enumerate(first.emitters):
        net_phase = item.phase_rotation_deg + (180 if item.polarity_inverted else 0)
        correction = (
            np.exp(-2j * np.pi * frequencies * item.relative_delay_ms / 1000.0)
            * np.exp(1j * np.deg2rad(net_phase))
        )
        np.testing.assert_allclose(
            np.abs(responses[index] * correction),
            np.abs(responses[index]),
            rtol=1e-13, atol=1e-13,
        )



def test_optimizer_uses_only_bins_with_two_or_more_active_emitters():
    frequencies = np.linspace(100.0, 2_500.0, 25)
    responses = np.ones((7, len(frequencies)), dtype=np.complex128)
    active = np.zeros(responses.shape, dtype=bool)
    active[1, :] = True
    active[0, :10] = True
    active[2, 10:20] = True
    # The final five bins contain only the reference and must not enter the objective.
    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([0.0]),
    )
    assert result.overlap_bin_count == 20
    assert result.score == pytest.approx(1.0)
    assert result.emitters[0].optimized
    assert result.emitters[1].is_reference
    assert result.emitters[1].optimized  # REW reference identity does not lock DSP controls.
    assert result.emitters[2].optimized
    assert all(not result.emitters[index].optimized for index in (3, 4, 5, 6))


def test_optimizer_accepts_nan_coherence_only_outside_active_masks():
    frequencies = np.linspace(100.0, 1_000.0, 20)
    responses = np.ones((7, len(frequencies)), dtype=np.complex128)
    active = np.zeros(responses.shape, dtype=bool)
    active[1, :] = True
    active[0, :] = True
    coherence = np.full(responses.shape, np.nan)
    coherence[active] = 1.0
    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([0.0]), coherence=coherence,
    )
    assert result.coherence_was_supplied
    assert result.overlap_bin_count == len(frequencies)


def test_optimizer_converts_relative_delays_to_legal_nonnegative_a10d_values():
    frequencies = np.linspace(100.0, 1_500.0, 40)
    responses = np.ones((7, len(frequencies)), dtype=np.complex128)
    active = np.ones(responses.shape, dtype=bool)
    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([-15.0, -10.0, 0.0, 10.0, 15.0]),
    )
    delays = np.array([item.delay_ms for item in result.emitters])
    assert np.min(delays) >= 0.0
    assert np.max(delays) <= 15.0
    assert np.ptp(delays) <= 15.0


def test_optimizer_applies_relative_corrections_to_nonzero_confirmed_delay_baseline():
    frequencies, responses, active, expected_corrections, _ = _synthetic_system()
    baseline = np.array([4.0, 3.0, 2.0, 1.0, 0.0, 5.0, 6.0])
    result = optimize_system_alignment(
        frequencies,
        responses,
        active_masks=active,
        delay_candidates_ms=np.arange(-1.0, 2.01, 0.5),
        current_delay_ms=baseline,
    )
    actual = np.array([item.delay_ms for item in result.emitters])
    np.testing.assert_allclose(
        actual, baseline + expected_corrections, atol=1e-10,
    )
    assert result.common_delay_offset_ms == pytest.approx(0.0)


def test_optimizer_shifts_all_absolute_delays_only_when_needed_for_legal_range():
    frequencies, responses, active, expected_corrections, _ = _synthetic_system()
    baseline = np.full(7, 0.1, dtype=np.float64)
    result = optimize_system_alignment(
        frequencies,
        responses,
        active_masks=active,
        delay_candidates_ms=np.arange(-1.0, 2.01, 0.5),
        current_delay_ms=baseline,
    )
    expected_offset = 0.9
    actual = np.array([item.delay_ms for item in result.emitters])
    np.testing.assert_allclose(
        actual, baseline + expected_corrections + expected_offset, atol=1e-10,
    )
    assert result.common_delay_offset_ms == pytest.approx(expected_offset)
    assert np.min(actual) >= 0.0
    assert np.max(actual) <= 15.0


def test_optimizer_rejects_invalid_current_delay_baseline():
    frequencies, responses, active, _, _ = _synthetic_system()
    for baseline in (
        np.zeros(6),
        np.full(7, np.nan),
        np.full(7, -0.1),
        np.full(7, 15.1),
    ):
        with pytest.raises(ValueError, match="current_delay_ms"):
            optimize_system_alignment(
                frequencies,
                responses,
                active_masks=active,
                delay_candidates_ms=np.array([0.0]),
                current_delay_ms=baseline,
            )


def test_polarity_can_be_prohibited_without_restricting_phase_rotation_range():
    frequencies = np.linspace(100.0, 1_000.0, 30)
    phases = np.array([240, 0, 0, 0, 0, 0, 0])
    responses = np.array([
        np.exp(-1j * np.deg2rad(phases[index])) * np.ones(len(frequencies))
        for index in range(7)
    ])
    active = np.ones(responses.shape, dtype=bool)
    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([0.0]),
        allow_polarity_inversion=False,
    )
    assert result.emitters[0].phase_rotation_deg == 240
    assert result.emitters[0].polarity_inverted is False


@pytest.mark.parametrize("delay_grid", [
    np.array([-1.0, -0.5, -0.1]),
    np.array([-16.0, 0.0, 1.0]),
    np.array([-1.0, 0.0, 16.0]),
    np.array([1.0, 0.0, 2.0]),
    np.array([False, True]),
])
def test_optimizer_rejects_invalid_delay_grids(delay_grid):
    frequencies, responses, active, _, _ = _synthetic_system()
    with pytest.raises(ValueError):
        optimize_system_alignment(
            frequencies, responses, active_masks=active,
            delay_candidates_ms=delay_grid,
        )


def test_optimizer_rejects_nonfinite_active_frfs_and_missing_reference_overlap():
    frequencies = np.linspace(100.0, 1_000.0, 20)
    responses = np.ones((7, len(frequencies)), dtype=np.complex128)
    active = np.ones(responses.shape, dtype=bool)
    responses[0, 0] = np.nan
    with pytest.raises(ValueError, match="active complex FRF"):
        optimize_system_alignment(
            frequencies, responses, active_masks=active,
            delay_candidates_ms=np.array([0.0]),
        )
    responses[0, 0] = 1.0
    active[1, :] = False
    with pytest.raises(ValueError, match="right CDT reference"):
        optimize_system_alignment(
            frequencies, responses, active_masks=active,
            delay_candidates_ms=np.array([0.0]),
        )



@pytest.mark.parametrize("active_masks", [
    np.ones((6, 20), dtype=bool),
    np.ones((7, 20), dtype=np.int8),
])
def test_optimizer_rejects_malformed_active_masks(active_masks):
    frequencies = np.linspace(100.0, 1_000.0, 20)
    responses = np.ones((7, 20), dtype=np.complex128)
    with pytest.raises(ValueError, match="active_masks"):
        optimize_system_alignment(
            frequencies, responses, active_masks=active_masks,
            delay_candidates_ms=np.array([0.0]),
        )



def test_optimizer_rejects_an_emitter_with_too_few_overlap_bins():
    frequencies = np.linspace(100.0, 1_000.0, 20)
    responses = np.ones((7, len(frequencies)), dtype=np.complex128)
    active = np.zeros(responses.shape, dtype=bool)
    active[1, :] = True
    active[0, :2] = True
    active[2, 2:5] = True
    with pytest.raises(ValueError, match="at least three usable bins"):
        optimize_system_alignment(
            frequencies, responses, active_masks=active,
            delay_candidates_ms=np.array([0.0]),
        )



def test_optimizer_rejects_overlap_clusters_disconnected_from_reference():
    frequencies = np.linspace(100.0, 1_000.0, 20)
    responses = np.ones((7, len(frequencies)), dtype=np.complex128)
    active = np.zeros(responses.shape, dtype=bool)
    active[1, :10] = True
    active[0, :10] = True
    active[2, 10:] = True
    active[3, 10:] = True
    with pytest.raises(ValueError, match="connected to the right CDT reference"):
        optimize_system_alignment(
            frequencies, responses, active_masks=active,
            delay_candidates_ms=np.array([0.0]),
        )



def test_two_emitter_search_matches_exhaustive_delay_and_phase_grid_with_multipath():
    frequencies = np.linspace(180.0, 1_800.0, 37)
    # Independent multi-path complex responses; only the left CDT and fixed
    # right CDT overlap, making the coordinate step an exhaustive 2-emitter solve.
    reference = (
        1.0 * np.exp(-2j * np.pi * frequencies * 0.0017)
        + 0.31 * np.exp(-2j * np.pi * frequencies * 0.0043)
        + 0.12 * np.exp(-2j * np.pi * frequencies * 0.0071)
    )
    target = (
        0.83 * np.exp(-2j * np.pi * frequencies * 0.0022)
        + 0.27 * np.exp(-2j * np.pi * frequencies * 0.0058)
        + 0.09 * np.exp(-2j * np.pi * frequencies * 0.0094)
    )
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    responses[1] = reference
    responses[0] = target
    active = np.zeros(responses.shape, dtype=bool)
    active[[0, 1], :] = True
    delay_grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=delay_grid,
    )

    from awave_phasealign.global_optimizer import _log_frequency_quadrature_weights
    frequency_weights = _log_frequency_quadrature_weights(
        frequencies, np.ones(len(frequencies), dtype=bool),
    )
    denominator = np.square(np.abs(reference) + np.abs(target))
    exhaustive_scores = []
    exhaustive_states = []
    for delay_ms in delay_grid:
        delayed = target * np.exp(-2j * np.pi * frequencies * delay_ms / 1000.0)
        for phase_deg in range(0, 360, 6):
            summed = reference + delayed * np.exp(1j * np.deg2rad(phase_deg))
            score = float(
                np.sum(frequency_weights * np.square(np.abs(summed)))
                / np.sum(frequency_weights * denominator)
            )
            exhaustive_scores.append(score)
            exhaustive_states.append((delay_ms, phase_deg))
    best_index = int(np.argmax(exhaustive_scores))

    assert result.score == pytest.approx(exhaustive_scores[best_index], abs=1e-12)
    target_result = result.emitters[0]
    net_phase = (
        target_result.phase_rotation_deg
        + (180 if target_result.polarity_inverted else 0)
    ) % 360
    assert target_result.relative_delay_ms == pytest.approx(
        exhaustive_states[best_index][0], abs=1e-12
    )
    assert net_phase == exhaustive_states[best_index][1]


def test_multireflection_seven_emitter_search_is_deterministic_and_never_regresses():
    rng = np.random.default_rng(20261205)
    frequencies = np.linspace(90.0, 2_400.0, 83)
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    active = np.ones(responses.shape, dtype=bool)
    for emitter in range(7):
        path_count = 4
        delays_s = rng.uniform(0.0, 0.012, size=path_count)
        gains = rng.uniform(0.08, 1.0, size=path_count)
        phases = rng.uniform(-np.pi, np.pi, size=path_count)
        responses[emitter] = sum(
            gain * np.exp(1j * phase)
            * np.exp(-2j * np.pi * frequencies * delay)
            for gain, phase, delay in zip(gains, phases, delays_s)
        )

    delay_grid = np.arange(-6.0, 6.01, 0.5)
    first = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=delay_grid, max_iterations=30,
    )
    second = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=delay_grid, max_iterations=30,
    )
    from awave_phasealign.global_optimizer import _log_frequency_quadrature_weights
    frequency_weights = _log_frequency_quadrature_weights(
        frequencies, np.ones(len(frequencies), dtype=bool),
    )
    baseline = float(
        np.sum(frequency_weights * np.square(np.abs(np.sum(responses, axis=0))))
        / np.sum(frequency_weights * np.square(np.sum(np.abs(responses), axis=0)))
    )

    assert first.score >= baseline - 1e-12
    assert first.score == pytest.approx(second.score, abs=1e-14)
    assert first.iterations == second.iterations
    assert first.evaluated_candidates == second.evaluated_candidates
    assert [
        (item.relative_delay_ms, item.phase_rotation_deg, item.polarity_inverted)
        for item in first.emitters
    ] == [
        (item.relative_delay_ms, item.phase_rotation_deg, item.polarity_inverted)
        for item in second.emitters
    ]
    actual_delays = np.array([item.delay_ms for item in first.emitters])
    assert np.min(actual_delays) >= -1e-12
    assert np.max(actual_delays) <= 15.0 + 1e-12


def test_optimizer_can_reach_exact_fifteen_millisecond_relative_delay_boundary():
    frequencies = np.linspace(100.0, 900.0, 41)
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    responses[1] = 1.0
    responses[0] = np.exp(2j * np.pi * frequencies * 0.015)
    active = np.zeros(responses.shape, dtype=bool)
    active[[0, 1], :] = True

    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([0.0, 15.0]),
    )

    assert result.emitters[0].relative_delay_ms == pytest.approx(15.0)
    assert result.emitters[0].delay_ms == pytest.approx(15.0)
    assert result.common_delay_offset_ms == pytest.approx(0.0)
    assert result.score > 0.999999999



def test_reference_overlap_strength_exposes_weak_tail_only_connections():
    frequencies = np.linspace(100.0, 1_000.0, 80)
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    responses[1] = 1.0
    # The emitter is marked valid across the sweep, but its entire measured
    # contribution is only a tiny residual tail relative to the reference.
    responses[0] = 1e-5 * np.exp(0.2j * np.arange(len(frequencies)))
    active = np.zeros(responses.shape, dtype=bool)
    active[[0, 1], :] = True

    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([0.0]),
    )

    item = result.emitters[0]
    assert item.optimized  # topologically connected; not a confidence claim
    assert item.overlap_bin_count == len(frequencies)
    assert item.reference_overlap_strength == pytest.approx(2e-5, rel=1e-9)
    assert result.emitters[1].reference_overlap_strength == 1.0


def test_reference_overlap_strength_is_bounded_and_level_sensitive():
    frequencies = np.linspace(100.0, 1_000.0, 60)
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    responses[1] = 2.0
    responses[0] = 2.0 * np.exp(0.3j * np.arange(len(frequencies)))
    active = np.zeros(responses.shape, dtype=bool)
    active[[0, 1], :] = True

    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([0.0]),
    )

    assert 0.0 <= result.emitters[0].reference_overlap_strength <= 1.0
    assert result.emitters[0].reference_overlap_strength == pytest.approx(1.0)


def test_front_stage_scope_excludes_rear_emitters_from_objective_and_recommendations():
    frequencies, responses, active, _, _ = _synthetic_system()
    first = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.arange(-1.0, 2.01, 0.5),
        alignment_scope="front_stage",
    )
    changed_rear = responses.copy()
    changed_rear[4] *= np.exp(1j * np.deg2rad(137.0)) * 4.0
    changed_rear[5] *= np.exp(-1j * np.deg2rad(91.0)) * 0.25
    second = optimize_system_alignment(
        frequencies, changed_rear, active_masks=active,
        delay_candidates_ms=np.arange(-1.0, 2.01, 0.5),
        alignment_scope="front_stage",
    )
    assert first.alignment_scope == "front_stage"
    assert first.score == pytest.approx(second.score, abs=1e-14)
    assert first.emitters[4].optimized is False
    assert first.emitters[5].optimized is False
    assert first.emitters[4].overlap_bin_count == 0
    assert first.emitters[5].overlap_bin_count == 0
    for index in (0, 1, 2, 3, 6):
        assert first.emitters[index] == second.emitters[index]


@pytest.mark.parametrize("scale", [1e-320, 1e-200, 1e200])
def test_optimizer_is_invariant_to_extreme_common_frf_amplitude_scale(scale):
    frequencies, responses, active, _, _ = _synthetic_system()
    baseline = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.arange(-1.0, 2.01, 0.5),
    )
    scaled = optimize_system_alignment(
        frequencies, responses * scale, active_masks=active,
        delay_candidates_ms=np.arange(-1.0, 2.01, 0.5),
    )
    # Subnormal inputs have coarser relative precision by definition; keep
    # the normal-range tolerance strict while allowing only the measured
    # floating-point quantization at 1e-320.
    score_tolerance = 1e-8 if scale < np.finfo(float).tiny else 1e-12
    assert scaled.score == pytest.approx(baseline.score, abs=score_tolerance)
    assert scaled.common_delay_offset_ms == pytest.approx(
        baseline.common_delay_offset_ms, abs=1e-12
    )
    assert [
        (item.relative_delay_ms, item.phase_rotation_deg, item.polarity_inverted)
        for item in scaled.emitters
    ] == [
        (item.relative_delay_ms, item.phase_rotation_deg, item.polarity_inverted)
        for item in baseline.emitters
    ]

@pytest.mark.parametrize("coherence_scale", [1e-300, 1e-320, np.nextafter(0.0, 1.0)])
def test_optimizer_is_invariant_to_extreme_common_coherence_scale(coherence_scale):
    frequencies = np.linspace(100.0, 1_500.0, 60)
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    responses[1] = 1.0
    responses[0] = np.exp(0.37j * np.arange(len(frequencies)))
    active = np.zeros(responses.shape, dtype=bool)
    active[[0, 1], :] = True
    delay_grid = np.array([-1.0, 0.0, 1.0])

    baseline = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=delay_grid,
    )
    coherence = np.zeros(responses.shape, dtype=np.float64)
    coherence[active] = coherence_scale
    scaled = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=delay_grid, coherence=coherence,
    )

    assert scaled.score == pytest.approx(baseline.score, abs=1e-12)
    assert [
        (item.relative_delay_ms, item.phase_rotation_deg, item.polarity_inverted)
        for item in scaled.emitters
    ] == [
        (item.relative_delay_ms, item.phase_rotation_deg, item.polarity_inverted)
        for item in baseline.emitters
    ]
 

def test_optimizer_preserves_phase_rotation_354_degree_boundary():
    frequencies = np.linspace(100.0, 1_000.0, 41)
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    responses[1] = 1.0
    responses[0] = np.exp(-1j * np.deg2rad(354.0))
    active = np.zeros(responses.shape, dtype=bool)
    active[[0, 1], :] = True

    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([0.0]),
    )

    target = result.emitters[0]
    net_phase = (
        target.phase_rotation_deg
        + (180 if target.polarity_inverted else 0)
    ) % 360
    assert net_phase == 354
    assert target.phase_rotation_deg == 174
    assert target.polarity_inverted is True

def test_optimizer_reports_frequency_extent_of_narrow_direct_reference_overlap():
    frequencies = np.geomspace(100.0, 10_000.0, 100)
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    active = np.zeros(responses.shape, dtype=bool)
    active[1, :] = True
    active[0, 40:43] = True
    responses[0] = 1.0
    responses[1] = 1.0

    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([0.0]),
    )

    emitter = result.emitters[0]
    assert emitter.optimized
    assert emitter.overlap_bin_count == 3
    assert emitter.direct_reference_overlap_low_hz == pytest.approx(frequencies[40])
    assert emitter.direct_reference_overlap_high_hz == pytest.approx(frequencies[42])
    assert emitter.direct_reference_overlap_span_octaves == pytest.approx(
        np.log2(frequencies[42] / frequencies[40])
    )
    assert emitter.direct_reference_overlap_span_octaves < 0.21
    assert result.emitters[2].direct_reference_overlap_low_hz is None
    assert result.emitters[2].direct_reference_overlap_high_hz is None
    assert result.emitters[2].direct_reference_overlap_span_octaves is None



def test_optimizer_is_invariant_to_frequency_sampling_density_per_octave():
    def solve(frequencies):
        responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
        phase = 90.0 * np.log2(frequencies / frequencies[0]) / np.log2(
            frequencies[-1] / frequencies[0]
        )
        responses[1] = 1.0
        responses[0] = np.exp(1j * np.deg2rad(phase))
        active = np.zeros(responses.shape, dtype=bool)
        active[[0, 1], :] = True
        return optimize_system_alignment(
            frequencies, responses, active_masks=active,
            delay_candidates_ms=np.array([0.0]),
        )

    uniform_log = np.geomspace(100.0, 10_000.0, 901)
    dense_low = np.geomspace(100.0, 1_000.0, 601)
    sparse_high = np.geomspace(1_000.0, 10_000.0, 301)[1:]
    nonuniform_log = np.concatenate((dense_low, sparse_high))

    uniform_result = solve(uniform_log)
    nonuniform_result = solve(nonuniform_log)
    uniform_emitter = uniform_result.emitters[0]
    nonuniform_emitter = nonuniform_result.emitters[0]

    uniform_net_phase = (
        uniform_emitter.phase_rotation_deg
        + (180 if uniform_emitter.polarity_inverted else 0)
    ) % 360
    nonuniform_net_phase = (
        nonuniform_emitter.phase_rotation_deg
        + (180 if nonuniform_emitter.polarity_inverted else 0)
    ) % 360
    phase_difference = abs((uniform_net_phase - nonuniform_net_phase + 180) % 360 - 180)
    # The 6-degree DSP phase grid can choose either adjacent state at an exact
    # midpoint; both are equivalent within one hardware step.
    assert phase_difference <= 6
    assert nonuniform_result.score == pytest.approx(uniform_result.score, abs=1e-7)


def test_log_frequency_quadrature_does_not_bridge_invalid_frequency_gaps():
    from awave_phasealign.global_optimizer import _log_frequency_quadrature_weights

    frequencies = np.geomspace(100.0, 10_000.0, 101)
    selected = np.zeros(len(frequencies), dtype=bool)
    selected[:10] = True
    selected[-10:] = True
    weights = _log_frequency_quadrature_weights(frequencies, selected)

    assert np.all(weights[10:-10] == 0.0)
    assert np.sum(weights[:10]) > 0.0
    assert np.sum(weights[-10:]) > 0.0
    assert np.sum(weights) == pytest.approx(
        (np.log2(frequencies[9]) - np.log2(frequencies[0]))
        + (np.log2(frequencies[-1]) - np.log2(frequencies[-10]))
    )


def test_bidirectional_coordinate_descent_escapes_update_order_local_maximum():
    frequencies = np.geomspace(100.0, 3_000.0, 40)
    rng = np.random.default_rng(0)
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    for emitter in (0, 1, 2):
        for _ in range(3):
            gain = rng.uniform(0.1, 1.0)
            phase = rng.uniform(-np.pi, np.pi)
            path_delay = rng.uniform(0.0, 0.01)
            responses[emitter] += (
                gain * np.exp(1j * phase)
                * np.exp(-2j * np.pi * frequencies * path_delay)
            )
    active = np.zeros(responses.shape, dtype=bool)
    active[[0, 1, 2], :] = True
    delay_grid = np.array([-1.0, 0.0, 1.0])
    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=delay_grid,
    )

    from awave_phasealign.global_optimizer import _log_frequency_quadrature_weights
    weights = _log_frequency_quadrature_weights(
        frequencies, np.ones(len(frequencies), dtype=bool),
    )
    denominator = np.sum(
        weights * np.square(np.sum(np.abs(responses[[0, 1, 2]]), axis=0))
    )
    phase_factors = np.exp(1j * np.deg2rad(np.arange(0, 360, 6)))
    states = [(delay, phase) for delay in delay_grid for phase in range(0, 360, 6)]
    best_score = -np.inf
    best_state = None
    for delay_0, phase_0 in states:
        contribution_0 = (
            responses[0] * np.exp(-2j * np.pi * frequencies * delay_0 / 1000.0)
            * np.exp(1j * np.deg2rad(phase_0))
        )
        for delay_2, phase_2 in states:
            contribution_2 = (
                responses[2] * np.exp(-2j * np.pi * frequencies * delay_2 / 1000.0)
                * np.exp(1j * np.deg2rad(phase_2))
            )
            summed = responses[1] + contribution_0 + contribution_2
            score = float(np.sum(weights * np.square(np.abs(summed))) / denominator)
            if score > best_score:
                best_score = score
                best_state = ((delay_0, phase_0), (delay_2, phase_2))

    # The reference channel is now an adjustable DSP emitter. Its extra
    # degree of freedom must not produce a worse result than the former
    # reference-fixed search space.
    assert result.score >= best_score - 1e-12
    assert result.emitters[1].optimized


@pytest.mark.parametrize("target_bins", [(3, 17, 34), (3, 4, 34)])
def test_optimizer_rejects_overlap_without_three_contiguous_weighted_bins(target_bins):
    frequencies = np.geomspace(100.0, 10_000.0, 40)
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    active = np.zeros(responses.shape, dtype=bool)
    active[1, :] = True  # right-CDT REW timing-reference measurement
    active[2, :] = True  # a broad emitter keeps the objective grid continuous
    active[0, list(target_bins)] = True  # no three-bin continuous overlap run
    responses[0] = 1.0
    responses[1] = 1.0
    responses[2] = 1.0

    with pytest.raises(ValueError, match="connected to the right CDT reference"):
        optimize_system_alignment(
            frequencies, responses, active_masks=active,
            delay_candidates_ms=np.array([0.0]),
        )



def test_optimizer_uses_phase_repeatability_as_distinct_reliability_weight():
    frequencies = np.geomspace(100.0, 1_000.0, 40)
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    responses[0, :20] = 1.0
    responses[0, 20:] = -1.0
    responses[1] = 1.0
    active = np.zeros(responses.shape, dtype=bool)
    active[[0, 1], :] = True

    low_band_reliable = np.zeros(responses.shape, dtype=np.float64)
    low_band_reliable[0, :20] = 1.0
    low_band_reliable[0, 20:] = 0.1
    low_band_reliable[1] = 1.0
    result_low = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([0.0]),
        phase_repeatability=low_band_reliable,
    )

    high_band_reliable = low_band_reliable.copy()
    high_band_reliable[0, :20] = 0.1
    high_band_reliable[0, 20:] = 1.0
    result_high = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([0.0]),
        phase_repeatability=high_band_reliable,
    )

    low_net_phase = (
        result_low.emitters[0].phase_rotation_deg
        + (180 if result_low.emitters[0].polarity_inverted else 0)
    ) % 360
    high_net_phase = (
        result_high.emitters[0].phase_rotation_deg
        + (180 if result_high.emitters[0].polarity_inverted else 0)
    ) % 360
    assert low_net_phase == 0
    assert high_net_phase == 180
    assert result_low.phase_repeatability_was_supplied
    assert result_high.phase_repeatability_was_supplied
    assert not result_low.coherence_was_supplied



@pytest.mark.parametrize(
    "bad_repeatability",
    [
        np.ones((7, 39)),
        np.full((7, 40), np.nan),
        np.full((7, 40), 1.01),
        np.full((7, 40), -0.01),
    ],
)
def test_optimizer_rejects_invalid_phase_repeatability_weights(bad_repeatability):
    frequencies = np.geomspace(100.0, 1_000.0, 40)
    responses = np.ones((7, len(frequencies)), dtype=np.complex128)
    active = np.ones(responses.shape, dtype=bool)
    with pytest.raises(ValueError, match="phase_repeatability"):
        optimize_system_alignment(
            frequencies, responses, active_masks=active,
            delay_candidates_ms=np.array([0.0]),
            phase_repeatability=bad_repeatability,
        )



def test_optimizer_can_adjust_right_cdt_dsp_while_preserving_its_measurement_reference_role():
    frequencies = np.linspace(100.0, 1_000.0, 24)
    responses = np.zeros((7, len(frequencies)), dtype=np.complex128)
    responses[1] = -1.0
    responses[2] = 1.0
    active = np.zeros(responses.shape, dtype=bool)
    active[[1, 2], :] = True
    result = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.array([0.0]),
    )
    reference = result.emitters[1]
    assert reference.is_reference is True
    assert reference.optimized is True
    assert reference.polarity_inverted is True
    assert reference.phase_rotation_deg == 0
    assert result.emitters[2].is_reference is False



def test_front_midbass_scope_excludes_subwoofer_and_rear_emitters_from_objective():
    frequencies, responses, active, _, _ = _synthetic_system()
    first = optimize_system_alignment(
        frequencies, responses, active_masks=active,
        delay_candidates_ms=np.arange(-1.0, 2.01, 0.5),
        alignment_scope="front_midbass",
    )
    changed_excluded = responses.copy()
    changed_excluded[4] *= np.exp(1j * np.deg2rad(137.0)) * 4.0
    changed_excluded[5] *= np.exp(-1j * np.deg2rad(91.0)) * 0.25
    changed_excluded[6] *= np.exp(1j * np.deg2rad(73.0)) * 2.0
    second = optimize_system_alignment(
        frequencies, changed_excluded, active_masks=active,
        delay_candidates_ms=np.arange(-1.0, 2.01, 0.5),
        alignment_scope="front_midbass",
    )
    assert first.alignment_scope == "front_midbass"
    assert first.score == pytest.approx(second.score, abs=1e-14)
    assert all(first.emitters[index] == second.emitters[index] for index in (0, 1, 2, 3))
    assert all(first.emitters[index].optimized is False for index in (4, 5, 6))


def test_front_stage_adjustable_groups_apply_one_rigid_front_correction():
    frequencies, responses, active, _, _ = _synthetic_system()
    result = optimize_system_alignment(
        frequencies,
        responses,
        active_masks=active,
        delay_candidates_ms=np.arange(-1.0, 2.01, 0.5),
        alignment_scope="front_stage",
        adjustable_groups=((0, 1, 2, 3), (6,)),
    )

    front = result.emitters[:4]
    front_net_phases = [
        (item.phase_rotation_deg + (180 if item.polarity_inverted else 0)) % 360
        for item in front
    ]
    assert len({round(item.relative_delay_ms, 12) for item in front}) == 1
    assert len(set(front_net_phases)) == 1
    assert all(item.optimized for item in front)
    assert result.emitters[6].optimized is True
    assert all(not result.emitters[index].optimized for index in (4, 5))
    assert all(result.emitters[index].relative_delay_ms == 0.0 for index in (4, 5))
    included = np.array([0, 1, 2, 3, 6])
    from awave_phasealign.global_optimizer import _log_frequency_quadrature_weights
    frequency_weights = _log_frequency_quadrature_weights(
        frequencies, np.ones(len(frequencies), dtype=bool),
    )
    baseline_components = responses[included]
    baseline_score = float(
        np.sum(
            frequency_weights
            * np.square(np.abs(np.sum(baseline_components, axis=0)))
        )
        / np.sum(
            frequency_weights
            * np.square(np.sum(np.abs(baseline_components), axis=0))
        )
    )
    assert result.score >= baseline_score - 1e-12


@pytest.mark.parametrize(
    "groups",
    [
        ((0, 1, 2), (6,)),
        ((0, 1, 2, 3), (6,), (2,)),
        ((0, 1, 2, 3),),
        ((0, 1, 2, 3), (4, 6)),
    ],
)
def test_front_stage_adjustable_groups_must_partition_only_included_emitters(groups):
    frequencies, responses, active, _, _ = _synthetic_system()
    with pytest.raises(ValueError, match="adjustable groups"):
        optimize_system_alignment(
            frequencies,
            responses,
            active_masks=active,
            delay_candidates_ms=np.array([0.0]),
            alignment_scope="front_stage",
            adjustable_groups=groups,
        )
