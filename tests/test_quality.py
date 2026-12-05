import numpy as np
import pytest

from awave_phasealign.signal_protocol import ComplexFrequencyResponse
from awave_phasealign.quality import assess_repeatability


def _response(transfer, *, valid=None, frequencies=None):
    h = np.asarray(transfer, dtype=np.complex128)
    f = np.linspace(100.0, 1000.0, len(h)) if frequencies is None else np.asarray(frequencies)
    mask = np.ones(len(h), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    magnitude_db = np.full(len(h), np.nan)
    phase_deg = np.full(len(h), np.nan)
    magnitude_db[mask] = 20 * np.log10(np.maximum(np.abs(h[mask]), 1e-15))
    phase_deg[mask] = np.rad2deg(np.unwrap(np.angle(h[mask])))
    return ComplexFrequencyResponse(
        frequencies_hz=f, transfer=h, magnitude_db=magnitude_db,
        phase_deg=phase_deg, time_origin_samples=0.0, valid_bins=mask,
    )


def test_identical_repeated_frfs_pass_repeatability_gate():
    f = np.linspace(100, 10_000, 128)
    h = (1.0 + 0.1 * np.sin(f / 700)) * np.exp(-2j * np.pi * f * 13.2 / 48_000)
    responses = [_response(h, frequencies=f) for _ in range(3)]
    report = assess_repeatability(responses)
    assert report.accepted
    assert report.measurement_count == 3
    assert report.valid_bin_count == len(f)
    assert report.magnitude_std_p95_db < 1e-10
    assert report.phase_std_p95_deg < 1e-5
    assert report.phase_consistency_p05 > 0.999999


def test_repeatability_gate_rejects_magnitude_and_phase_variation():
    f = np.linspace(100, 10_000, 128)
    h = np.ones(len(f), dtype=np.complex128)
    altered = 1.5 * np.exp(1j * np.deg2rad(30)) * h
    report = assess_repeatability(
        [_response(h, frequencies=f), _response(altered, frequencies=f)]
    )
    assert not report.accepted
    assert report.magnitude_std_p95_db > 1.0
    assert report.phase_std_p95_deg > 10.0
    assert any("magnitude spread" in reason for reason in report.reasons)


def test_repeatability_uses_common_valid_bins_and_masks_deep_nulls():
    f = np.linspace(100, 1000, 12)
    h = np.ones(len(f), dtype=np.complex128)
    h[5] = 1e-8
    valid_a = np.ones(len(f), dtype=bool)
    valid_b = np.ones(len(f), dtype=bool)
    valid_b[3] = False
    report = assess_repeatability(
        [_response(h, valid=valid_a, frequencies=f),
         _response(h, valid=valid_b, frequencies=f)]
    )
    assert report.accepted
    assert not report.valid_bins[3]
    assert not report.valid_bins[5]
    assert np.isnan(report.magnitude_std_db[3])
    assert np.isnan(report.phase_std_deg[5])


def test_repeatability_rejects_incompatible_grids_and_single_measurement():
    h = np.ones(16, dtype=np.complex128)
    a = _response(h)
    with pytest.raises(ValueError):
        assess_repeatability([a])
    b = _response(h, frequencies=np.linspace(101, 1001, 16))
    with pytest.raises(ValueError):
        assess_repeatability([a, b])


def test_repeatability_validates_thresholds_and_band():
    h = np.ones(16, dtype=np.complex128)
    a = _response(h)
    with pytest.raises(ValueError):
        assess_repeatability([a, a], max_phase_std_p95_deg=0)
    with pytest.raises(ValueError):
        assess_repeatability([a, a], band_hz=(500, 100))
