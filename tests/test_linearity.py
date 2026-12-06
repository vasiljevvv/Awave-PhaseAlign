from dataclasses import dataclass

import numpy as np
import pytest

from awave_phasealign.linearity import compare_level_responses
from awave_phasealign.signal_protocol import (
    ProtocolConfig, build_protocol, compute_complex_frf_from_sweep,
)


@dataclass
class FakeFRF:
    frequencies_hz: np.ndarray
    transfer: np.ndarray
    valid_bins: np.ndarray
    time_origin_samples: float = 0.0


def make_frf(transfer, valid=None, *, origin=0.0):
    frequencies = np.linspace(100.0, 10_000.0, len(transfer))
    if valid is None:
        valid = np.ones(len(transfer), dtype=bool)
    return FakeFRF(frequencies, np.asarray(transfer, dtype=complex),
                   np.asarray(valid, dtype=bool), origin)


def compare(a, b, **kwargs):
    defaults = dict(
        low_context_fingerprint="same-system",
        high_context_fingerprint="same-system",
        low_reference_fingerprint="right-cdt-marker-v1",
        high_reference_fingerprint="right-cdt-marker-v1",
        max_magnitude_delta_db=0.25,
        max_phase_delta_deg=3.0,
        min_compared_bins=12,
    )
    defaults.update(kwargs)
    return compare_level_responses(a, b, **defaults)


def test_identical_normalized_complex_frf_passes_across_excitation_levels():
    phase = np.linspace(-2.8, 2.8, 64)
    low = make_frf(np.exp(1j * phase))
    # When the acoustic path is linear, Y and X scale together and Y/X
    # remains unchanged even though the digital sweep level differs.
    high = make_frf(np.exp(1j * phase))
    report = compare(low, high)
    assert report.accepted
    assert report.compared_bin_count == 64
    assert report.max_abs_magnitude_delta_db == pytest.approx(0.0, abs=1e-12)
    assert report.max_abs_phase_delta_deg == pytest.approx(0.0, abs=1e-10)


def test_constant_path_response_is_not_hidden_by_playback_normalization():
    low = make_frf(np.ones(64, dtype=complex))
    high = make_frf(np.ones(64, dtype=complex))
    report = compare(low, high)
    assert report.accepted
    assert report.max_abs_magnitude_delta_db == pytest.approx(0.0)
    assert report.max_abs_phase_delta_deg == pytest.approx(0.0)


def test_level_dependent_compression_is_flagged_in_magnitude():
    low = make_frf(np.ones(64, dtype=complex))
    high = make_frf(np.full(64, 10 ** (-0.8 / 20), dtype=complex))
    report = compare(low, high)
    assert not report.accepted
    assert np.all(report.failed_bins)
    assert report.max_abs_magnitude_delta_db == pytest.approx(0.8)


def test_level_dependent_phase_rotation_is_flagged():
    low = make_frf(np.ones(64, dtype=complex))
    high = make_frf(np.full(64, np.exp(1j * np.deg2rad(7.0)), dtype=complex))
    report = compare(low, high)
    assert not report.accepted
    assert report.max_abs_phase_delta_deg == pytest.approx(7.0)


def test_invalid_bins_are_excluded_and_insufficient_overlap_is_rejected():
    low = make_frf(np.ones(64, dtype=complex))
    mask = np.zeros(64, dtype=bool)
    mask[:8] = True
    high = make_frf(np.ones(64, dtype=complex), mask)
    report = compare(low, high)
    assert not report.accepted
    assert report.compared_bin_count == 8
    assert "insufficient common valid" in report.reasons[0]


def test_different_measurement_contexts_are_rejected():
    low = make_frf(np.ones(64, dtype=complex))
    high = make_frf(np.ones(64, dtype=complex))
    with pytest.raises(ValueError, match="same measurement context"):
        compare(low, high, high_context_fingerprint="changed")


def test_different_reference_paths_are_rejected():
    low = make_frf(np.ones(64, dtype=complex))
    high = make_frf(np.ones(64, dtype=complex))
    with pytest.raises(ValueError, match="same acoustic reference"):
        compare(low, high, high_reference_fingerprint="changed")


def test_frequency_grid_and_phase_origin_must_match():
    low = make_frf(np.ones(64, dtype=complex))
    other_grid = make_frf(np.ones(64, dtype=complex))
    other_grid.frequencies_hz[3] += 0.1
    with pytest.raises(ValueError, match="identical frequency grid"):
        compare(low, other_grid)
    other_origin = make_frf(np.ones(64, dtype=complex), origin=0.25)
    with pytest.raises(ValueError, match="phase/time origin"):
        compare(low, other_origin)


def test_tolerance_is_explicit_and_positive():
    low = make_frf(np.ones(64, dtype=complex))
    high = make_frf(np.ones(64, dtype=complex))
    with pytest.raises(ValueError, match="positive and finite"):
        compare(low, high, max_phase_delta_deg=0.0)


def test_generated_sweeps_at_different_levels_produce_same_normalized_frf():
    sample_rate = 48_000
    responses = []
    for level in (0.06, 0.12):
        protocol = build_protocol(ProtocolConfig(
            sample_rate=sample_rate,
            sweep_duration_s=1.0,
            sweep_start_hz=40.0,
            sweep_end_hz=18_000.0,
            sweep_level=level,
        ))
        start = protocol.sweep_start_sample
        stop = start + protocol.sweep_length_samples
        excitation = protocol.stereo[start:stop, 0]
        recording = np.zeros(protocol.stereo.shape[0], dtype=np.float64)
        recording[start:stop] = 0.73 * excitation
        frf = compute_complex_frf_from_sweep(
            recording,
            excitation,
            float(start),
            sample_rate=sample_rate,
            pre_s=0.075,
            post_s=0.1,
            sweep_start_hz=40.0,
            sweep_end_hz=18_000.0,
            fft_length=65_536,
        )
        responses.append(frf)

    report = compare(responses[0], responses[1])
    assert report.accepted
    assert report.compared_bin_count > 100
    assert report.max_abs_magnitude_delta_db < 1e-8
    assert report.max_abs_phase_delta_deg < 1e-8



def test_linearity_rejects_non_monotonic_frequency_grid_and_nonfinite_phase_origin():
    low = make_frf(np.ones(64, dtype=complex))
    high = make_frf(np.ones(64, dtype=complex))
    low.frequencies_hz[10] = low.frequencies_hz[9]
    high.frequencies_hz[10] = high.frequencies_hz[9]
    with pytest.raises(ValueError, match="strictly increasing"):
        compare(low, high)

    low = make_frf(np.ones(64, dtype=complex), origin=float("nan"))
    high = make_frf(np.ones(64, dtype=complex), origin=float("nan"))
    with pytest.raises(ValueError, match="phase/time origins must be finite"):
        compare(low, high)
