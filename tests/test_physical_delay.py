import numpy as np
import pytest

from awave_phasealign.physical_delay import derive_acoustic_delay_targets


def test_microphone_arrivals_calculate_all_seven_delays_without_geometry():
    arrivals = np.array([
        [3.0, 3.01, 2.99], [4.0, 4.01, 3.99],
        [3.5, 3.49, 3.51], [3.6, 3.61, 3.59],
        [4.2, 4.19, 4.21], [4.3, 4.31, 4.29],
        [5.0, 5.01, 4.99],
    ])
    result = derive_acoustic_delay_targets(arrivals, np.zeros(7), max_relative_uncertainty_ms=0.05)
    assert result.target_delays_ms == pytest.approx((2.0, 1.0, 1.5, 1.4, 0.8, 0.7, 0.0))
    assert result.geometry_residual_ms is None
    assert result.sound_speed_m_s is None
    assert result.measurement_count == 3
    assert result.method == "microphone_arrival_median_with_repeatability_bound"


def test_existing_delays_are_removed_from_measured_arrival_before_recalculation():
    arrivals = np.array([
        [5.0, 5.01, 4.99], [4.0, 4.01, 3.99],
        [4.5, 4.49, 4.51], [4.6, 4.61, 4.59],
        [5.2, 5.19, 5.21], [5.3, 5.31, 5.29],
        [6.0, 6.01, 5.99],
    ])
    current = np.array([2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    result = derive_acoustic_delay_targets(arrivals, current, max_relative_uncertainty_ms=0.05)
    assert result.target_delays_ms[0] == pytest.approx(3.0)
    assert result.target_delays_ms[1] == pytest.approx(3.0)
    assert result.target_delays_ms[2] == pytest.approx(1.5)


def test_microphone_delay_calculation_rejects_unrepeatable_arrivals():
    arrivals = np.tile(np.array([1.0, 2.0, 3.0])[:, None], (1, 7)).T
    arrivals[0, 0] += 0.2
    with pytest.raises(ValueError, match="repeatability is insufficient"):
        derive_acoustic_delay_targets(arrivals, np.zeros(7), max_relative_uncertainty_ms=0.05)


def test_microphone_delay_calculation_requires_all_seven_emitters_and_three_repeats():
    with pytest.raises(ValueError, match="shape"):
        derive_acoustic_delay_targets(np.zeros((7, 2)), np.zeros(7), max_relative_uncertainty_ms=0.05)
    with pytest.raises(ValueError, match="all seven emitters"):
        derive_acoustic_delay_targets(
            np.zeros((7, 3)), np.zeros(7), participating_emitter_indices=(0, 1),
            max_relative_uncertainty_ms=0.05,
        )


def test_microphone_delay_targets_respect_a10d_limits():
    arrivals = np.array([
        [0.0, 0.0, 0.0], [20.0, 20.0, 20.0],
        [2.0, 2.0, 2.0], [3.0, 3.0, 3.0],
        [4.0, 4.0, 4.0], [5.0, 5.0, 5.0],
        [6.0, 6.0, 6.0],
    ])
    with pytest.raises(ValueError, match="cannot fit"):
        derive_acoustic_delay_targets(arrivals, np.zeros(7), max_relative_uncertainty_ms=0.01)
