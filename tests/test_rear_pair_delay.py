import numpy as np
import pytest

from awave_phasealign.rear_pair_delay import optimize_rear_pair_delay


def _rear_case(left_phase_delay_ms=2.0, right_phase_delay_ms=0.0, baseline=None, weights=None):
    frequency = np.linspace(80.0, 500.0, 96)
    responses = np.ones((7, len(frequency)), dtype=np.complex128)
    responses[4] = np.exp(-2j * np.pi * frequency * left_phase_delay_ms / 1000.0)
    responses[5] = np.exp(-2j * np.pi * frequency * right_phase_delay_ms / 1000.0)
    masks = np.zeros((7, len(frequency)), dtype=bool)
    masks[[4, 5]] = True
    if baseline is None:
        baseline = np.array([0.0, 0.25, 0.5, 0.75, 3.0, 4.0, 1.5])
    result = optimize_rear_pair_delay(
        frequency,
        responses,
        active_masks=masks,
        current_delay_ms=np.asarray(baseline, dtype=float),
        shift_candidates_ms=np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        phase_repeatability=weights,
    )
    return result


def test_rear_pair_optimizer_only_changes_tonemix_and_uses_repeatability_weights():
    weights = np.zeros((7, 96), dtype=float)
    weights[4] = 0.9
    weights[5] = 0.8
    result = _rear_case(weights=weights)
    assert result.objective_emitter_indices == (4, 5)
    assert result.phase_repeatability_was_supplied
    assert result.delay_shifts_ms[:4] == (0.0, 0.0, 0.0, 0.0)
    assert result.delay_shifts_ms[6] == 0.0
    assert result.delay_shifts_ms[4] == pytest.approx(-1.0)
    assert result.delay_shifts_ms[5] == pytest.approx(1.0)
    assert result.target_delays_ms[4] == pytest.approx(2.0)
    assert result.target_delays_ms[5] == pytest.approx(5.0)
    assert result.objective_score == pytest.approx(1.0, abs=1e-10)
    assert result.overlap_bin_count == 96
    assert result.evaluated_candidates > 0


def test_rear_pair_optimizer_uses_only_active_repeatability_values():
    weights = np.full((7, 96), np.nan, dtype=float)
    weights[4] = 1.0
    weights[5] = 1.0
    result = _rear_case(weights=weights)
    assert result.overlap_bin_count == 96


def test_rear_pair_optimizer_rejects_invalid_active_repeatability():
    weights = np.ones((7, 96), dtype=float)
    weights[5, 10] = 1.01
    with pytest.raises(ValueError, match="finite and in"):
        _rear_case(weights=weights)


def test_rear_pair_optimizer_requires_three_common_repeatable_bins():
    frequency = np.array([100.0, 200.0, 300.0, 400.0])
    responses = np.ones((7, 4), dtype=np.complex128)
    masks = np.zeros((7, 4), dtype=bool)
    masks[4, :2] = True
    masks[5, 2:] = True
    with pytest.raises(ValueError, match="three common repeatable"):
        optimize_rear_pair_delay(
            frequency, responses, active_masks=masks,
            current_delay_ms=np.zeros(7),
            shift_candidates_ms=np.array([0.0]),
            phase_repeatability=np.ones((7, 4)),
        )


def test_rear_pair_optimizer_rejects_stale_or_out_of_range_baseline():
    frequency = np.linspace(100.0, 300.0, 8)
    responses = np.ones((7, 8), dtype=np.complex128)
    masks = np.zeros((7, 8), dtype=bool)
    masks[[4, 5]] = True
    with pytest.raises(ValueError, match="0..15"):
        optimize_rear_pair_delay(
            frequency, responses, active_masks=masks,
            current_delay_ms=np.array([0, 0, 0, 0, 15.1, 0, 0]),
            shift_candidates_ms=np.array([0.0]),
            phase_repeatability=np.ones((7, 8)),
        )
