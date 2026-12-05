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
    assert not result.emitters[1].optimized
    assert all(not item.is_reference for index, item in enumerate(result.emitters) if index != 1)
    assert all(item.overlap_bin_count == 100 for item in result.emitters)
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
    assert [item.phase_rotation_deg for item in result.emitters] == [30, 0, 60, 120, 60, 120, 0]
    assert [item.polarity_inverted for item in result.emitters] == [
        False, False, False, False, True, True, True,
    ]
    assert result.emitters[1].delay_ms == pytest.approx(1.0)
    assert result.emitters[1].phase_rotation_deg == 0
    assert result.emitters[1].polarity_inverted is False
    assert result.common_delay_offset_ms == pytest.approx(1.0)
    assert result.score > 0.999999
    assert result.converged
    assert result.phase_model_verified is False
    assert not result.coherence_was_supplied
    assert result.optimization_method == "coordinate_descent_local_candidate"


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
    assert not result.emitters[1].optimized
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
