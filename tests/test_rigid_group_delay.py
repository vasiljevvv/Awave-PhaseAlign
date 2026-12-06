import numpy as np
import pytest

from awave_phasealign.rigid_group_delay import optimize_front_subwoofer_rigid_delay


def _case(front_delay_ms, sub_delay_ms, baseline):
    f = np.linspace(45.0, 180.0, 80)
    h = np.zeros((7, len(f)), dtype=np.complex128)
    front = np.exp(-2j * np.pi * f * front_delay_ms / 1000.0)
    sub = np.exp(-2j * np.pi * f * sub_delay_ms / 1000.0)
    h[2] = front
    h[3] = front
    h[6] = sub
    masks = np.zeros(h.shape, dtype=bool)
    masks[[2, 3, 6]] = True
    result = optimize_front_subwoofer_rigid_delay(
        f, h, active_masks=masks,
        current_delay_ms=np.asarray(baseline, dtype=float),
        shift_candidates_ms=np.arange(-5.0, 5.01, 0.5),
    )
    return result


def test_late_subwoofer_delays_entire_front_block_when_sub_cannot_be_advanced():
    baseline = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    result = _case(0.0, 3.0, baseline)
    assert result.front_block_shift_ms == pytest.approx(3.0, abs=0.5)
    assert result.subwoofer_shift_ms == pytest.approx(0.0)
    assert result.delay_shifts_ms[:4] == (3.0, 3.0, 3.0, 3.0)
    assert result.delay_shifts_ms[4:] == (0.0, 0.0, 0.0)
    assert result.target_delays_ms[:4] == (3.0, 3.0, 3.0, 3.0)


def test_late_front_can_be_aligned_by_advancing_sub_within_existing_delay_headroom():
    baseline = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0]
    # The measured sub response includes its existing 5 ms DSP delay.
    result = _case(3.0, 5.0, baseline)
    assert result.front_block_shift_ms == pytest.approx(0.0)
    assert result.subwoofer_shift_ms == pytest.approx(-2.0, abs=0.5)
    assert result.target_delays_ms[6] == pytest.approx(3.0, abs=0.5)


def test_front_block_and_subwoofer_can_only_move_as_rigid_groups():
    baseline = [2.0, 2.5, 3.0, 3.5, 0.0, 0.0, 0.0]
    result = _case(0.0, 2.0, baseline)
    assert len(set(result.delay_shifts_ms[:4])) == 1
    assert result.delay_shifts_ms[4:6] == (0.0, 0.0)
    assert all(0.0 <= result.target_delays_ms[index] <= 15.0 for index in (0, 1, 2, 3))


def test_zero_shift_remains_a_valid_fallback_at_absolute_a10d_boundaries():
    baseline = [15.0, 15.0, 15.0, 15.0, 0.0, 0.0, 15.0]
    result = _case(0.0, 0.0, baseline)
    assert result.front_block_shift_ms == 0.0
    assert result.subwoofer_shift_ms == 0.0
    assert all(0.0 <= value <= 15.0 for value in result.target_delays_ms)


def test_objective_requires_measured_overlap_between_both_r6_and_subwoofer():
    f = np.linspace(40.0, 180.0, 30)
    h = np.ones((7, len(f)), dtype=np.complex128)
    masks = np.zeros(h.shape, dtype=bool)
    masks[2, :10] = True
    masks[3, 10:20] = True
    masks[6, 20:] = True
    with pytest.raises(ValueError, match="three common usable overlap bins"):
        optimize_front_subwoofer_rigid_delay(
            f, h, active_masks=masks,
            current_delay_ms=np.zeros(7),
            shift_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )
