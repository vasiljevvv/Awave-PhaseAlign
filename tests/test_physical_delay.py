import numpy as np
import pytest

from awave_phasealign.physical_delay import derive_physical_delay_targets


def _arrivals(distances, current=None, sound_speed=343.0):
    current = np.zeros(7) if current is None else np.asarray(current, dtype=float)
    return np.asarray(distances, dtype=float) / sound_speed * 1000.0 + current


def test_nearer_left_emitter_receives_more_delay_than_farther_right():
    distances = np.array([0.80, 1.40, 1.10, 1.20, 1.50, 1.60, 1.80])
    current = np.zeros(7)
    result = derive_physical_delay_targets(
        _arrivals(distances, current), current, distances,
        participating_emitter_indices=(0, 1), reference_emitter_index=1,
        geometry_tolerance_ms=0.01,
    )
    assert result.target_delays_ms[0] == pytest.approx((1.40 - 0.80) / 343.0 * 1000.0)
    assert result.target_delays_ms[1] == pytest.approx(0.0)
    assert result.target_delays_ms[0] > result.target_delays_ms[1]


def test_existing_dsp_delay_is_removed_before_comparing_acoustic_paths():
    distances = np.array([0.80, 1.40, 1.10, 1.20, 1.50, 1.60, 1.80])
    current = np.array([2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    result = derive_physical_delay_targets(
        _arrivals(distances, current), current, distances,
        participating_emitter_indices=(0, 1), reference_emitter_index=1,
        geometry_tolerance_ms=0.01,
    )
    assert result.target_delays_ms[0] == pytest.approx(1.0 + (1.40 - 0.80) / 343.0 * 1000.0)
    assert result.target_delays_ms[1] == pytest.approx(1.0)


def test_geometry_conflict_blocks_a_recommendation():
    distances = np.array([0.80, 1.40, 1.10, 1.20, 1.50, 1.60, 1.80])
    arrivals = _arrivals(distances)
    arrivals[0] += 1.0
    with pytest.raises(ValueError, match="conflicts with speaker geometry"):
        derive_physical_delay_targets(
            arrivals, np.zeros(7), distances,
            participating_emitter_indices=(0, 1), reference_emitter_index=1,
            geometry_tolerance_ms=0.1,
        )


def test_alignment_is_rejected_when_delay_span_exceeds_a10d_range():
    distances = np.array([0.1, 6.0, 1.1, 1.2, 1.5, 1.6, 1.8])
    with pytest.raises(ValueError, match="cannot fit"):
        derive_physical_delay_targets(
            _arrivals(distances), np.zeros(7), distances,
            participating_emitter_indices=(0, 1), reference_emitter_index=1,
            geometry_tolerance_ms=0.01,
        )


def test_all_recommended_absolute_delays_are_nonnegative():
    distances = np.array([0.80, 1.40, 1.10, 1.20, 1.50, 1.60, 1.80])
    current = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    result = derive_physical_delay_targets(
        _arrivals(distances, current), current, distances,
        participating_emitter_indices=tuple(range(7)), reference_emitter_index=1,
        geometry_tolerance_ms=0.01,
    )
    assert all(0.0 <= value <= 15.0 for value in result.target_delays_ms)


@pytest.mark.parametrize("bad", [
    np.array([np.nan, 0, 0, 0, 0, 0, 0], dtype=float),
    np.array([-0.1, 0, 0, 0, 0, 0, 0], dtype=float),
])
def test_invalid_current_dsp_delay_is_rejected(bad):
    distances = np.array([0.80, 1.40, 1.10, 1.20, 1.50, 1.60, 1.80])
    with pytest.raises(ValueError, match="current A10D delays"):
        derive_physical_delay_targets(
            _arrivals(distances), bad, distances,
            participating_emitter_indices=(0, 1), reference_emitter_index=1,
            geometry_tolerance_ms=0.01,
        )
