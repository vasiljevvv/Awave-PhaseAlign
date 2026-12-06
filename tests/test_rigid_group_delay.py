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



def test_objective_score_preserves_phase_repeatability_weights():
    from awave_phasealign.global_optimizer import _log_frequency_quadrature_weights

    f = np.linspace(45.0, 180.0, 60)
    h = np.zeros((7, len(f)), dtype=np.complex128)
    h[2] = np.exp(-2j * np.pi * f * 1.7 / 1000.0)
    h[3] = np.exp(-2j * np.pi * f * 2.1 / 1000.0)
    h[6] = np.exp(-2j * np.pi * f * 4.4 / 1000.0)
    masks = np.zeros(h.shape, dtype=bool)
    masks[[2, 3, 6]] = True
    repeatability = np.zeros(h.shape, dtype=float)
    repeatability[2] = 1.0
    repeatability[3] = np.linspace(0.2, 1.0, len(f))
    repeatability[6] = np.linspace(1.0, 0.3, len(f))

    result = optimize_front_subwoofer_rigid_delay(
        f, h, active_masks=masks,
        current_delay_ms=np.zeros(7),
        shift_candidates_ms=np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        phase_repeatability=repeatability,
    )

    usable = np.all(repeatability[[2, 3, 6]] > 0.0, axis=0)
    quadrature = _log_frequency_quadrature_weights(f, usable)[usable]
    reliability = np.mean(repeatability[[2, 3, 6]][:, usable], axis=0)
    selected_f = f[usable]
    adjusted = np.vstack((h[2, usable], h[3, usable], h[6, usable])).copy()
    front_factor = np.exp(-2j * np.pi * selected_f * result.front_block_shift_ms / 1000.0)
    sub_factor = np.exp(-2j * np.pi * selected_f * result.subwoofer_shift_ms / 1000.0)
    adjusted[:2] *= front_factor
    adjusted[2] *= sub_factor
    weighted = quadrature * reliability
    expected = np.sum(weighted * np.abs(np.sum(adjusted, axis=0)) ** 2) / np.sum(
        weighted * 9.0
    )
    assert result.objective_score == pytest.approx(expected, rel=1e-12, abs=1e-12)
