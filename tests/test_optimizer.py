import numpy as np
import pytest
from awave_phasealign import optimize_alignment


def test_recovers_known_phase_and_delay():
    f = np.geomspace(65, 400, 180)
    expected_delay_ms = 1.5
    expected_phase = 42
    reference = np.ones(f.size, dtype=complex)
    target = np.exp(1j * np.deg2rad(-expected_phase)) * np.exp(
        2j * np.pi * f * expected_delay_ms / 1000
    )
    result = optimize_alignment(
        f, reference, target, band_hz=(70, 390),
        delay_min_ms=-3, delay_max_ms=3, delay_step_ms=0.05,
    )
    assert result.delay_ms == pytest.approx(expected_delay_ms, abs=0.051)
    assert result.phase_rotation_deg == expected_phase
    assert result.score > 0.999


def test_phase_is_only_valid_a10d_step():
    f = np.geomspace(70, 350, 20)
    result = optimize_alignment(
        f, np.ones(20), np.ones(20, dtype=complex), band_hz=(70, 350),
        delay_min_ms=0, delay_max_ms=0,
    )
    assert 0 <= result.phase_rotation_deg <= 354
    assert result.phase_rotation_deg % 6 == 0


def test_rejects_bad_coherence():
    f = np.geomspace(70, 350, 20)
    with pytest.raises(ValueError):
        optimize_alignment(
            f, np.ones(20), np.ones(20), coherence=np.full(20, 1.1),
            band_hz=(70, 350),
        )


def test_rejects_non_monotonic_frequency():
    f = np.array([70, 100, 90, 200])
    with pytest.raises(ValueError):
        optimize_alignment(f, np.ones(4), np.ones(4), band_hz=(70, 200))
