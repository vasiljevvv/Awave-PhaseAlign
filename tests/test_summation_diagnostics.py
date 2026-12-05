import numpy as np
import pytest

from awave_phasealign.summation_diagnostics import (
    A10D_SUMMATION_GROUPS,
    diagnose_complex_summation,
)


def _inputs(bin_count=64):
    frequencies = np.geomspace(25.0, 18000.0, bin_count)
    responses = np.zeros((7, bin_count), dtype=np.complex128)
    masks = np.ones((7, bin_count), dtype=bool)
    return frequencies, responses, masks


def test_complex_sum_matches_simultaneous_measurement():
    frequencies, responses, masks = _inputs()
    phase = np.linspace(-0.7, 1.1, len(frequencies))
    responses[0] = 0.8 * np.exp(1j * phase)
    responses[1] = 0.6 * np.exp(1j * (phase + 0.25))
    measured = responses[0] + responses[1]

    result = diagnose_complex_summation(
        frequencies, responses, masks, measured, np.ones(len(frequencies), bool),
        emitter_indices=(0, 1),
    )

    assert result.status == "available"
    assert result.frequency_bin_count == len(frequencies)
    assert result.weighted_rms_complex_residual_fraction == pytest.approx(0.0, abs=1e-14)
    assert result.weighted_median_magnitude_error_db == pytest.approx(0.0, abs=1e-12)
    assert result.weighted_median_phase_error_deg == pytest.approx(0.0, abs=1e-12)
    assert result.weighted_median_overlap_balance > 0.0


def test_four_emitter_group_uses_measured_contribution_balance():
    frequencies, responses, masks = _inputs()
    phases = (0.0, 0.2, -0.3, 0.4)
    for index, phase in enumerate(phases):
        responses[index] = 0.5 * np.exp(1j * phase)
    measured = np.sum(responses[:4], axis=0)

    result = diagnose_complex_summation(
        frequencies, responses, masks, measured, np.ones(len(frequencies), bool),
        emitter_indices=(0, 1, 2, 3),
    )

    assert result.status == "available"
    assert result.weighted_median_overlap_balance == pytest.approx(1.0)
    assert result.weighted_rms_complex_residual_fraction == pytest.approx(0.0, abs=1e-14)


def test_complex_cancellation_is_reported_without_undefined_phase_error():
    frequencies, responses, masks = _inputs()
    responses[2] = 1.0 + 0.0j
    responses[3] = -1.0 + 0.0j
    measured = np.zeros(len(frequencies), dtype=np.complex128)

    result = diagnose_complex_summation(
        frequencies, responses, masks, measured, np.ones(len(frequencies), bool),
        emitter_indices=(2, 3),
    )

    assert result.status == "available"
    assert result.weighted_median_predicted_cancellation_ratio == pytest.approx(0.0)
    assert result.weighted_median_measured_cancellation_ratio == pytest.approx(0.0)
    assert result.weighted_median_phase_error_deg is None


def test_only_common_valid_bins_are_used_and_missing_overlap_is_not_a_failure():
    frequencies, responses, masks = _inputs()
    responses[0] = 1.0 + 0.0j
    responses[1] = 0.5 + 0.0j
    combined = responses[0] + responses[1]
    combined_mask = np.ones(len(frequencies), dtype=bool)
    combined_mask[:10] = False
    masks[1, 10:20] = False

    result = diagnose_complex_summation(
        frequencies, responses, masks, combined, combined_mask,
        emitter_indices=(0, 1),
    )

    assert result.frequency_bin_count == len(frequencies) - 20
    assert result.status == "available"

    masks[1] = False
    unavailable = diagnose_complex_summation(
        frequencies, responses, masks, combined, combined_mask,
        emitter_indices=(0, 1),
    )
    assert unavailable.status == "insufficient_common_valid_data"
    assert unavailable.frequency_bin_count == 0


def test_single_contributor_bins_do_not_masquerade_as_crossover_overlap():
    frequencies, responses, masks = _inputs()
    responses[0] = 1.0 + 0.0j
    responses[1] = 0.0 + 0.0j
    measured = responses[0].copy()

    result = diagnose_complex_summation(
        frequencies, responses, masks, measured, np.ones(len(frequencies), bool),
        emitter_indices=(0, 1),
    )

    assert result.status == "insufficient_common_overlap_data"
    assert result.frequency_bin_count == 0


def test_emitter_indices_are_validated_and_documented_groups_match_system_contract():
    frequencies, responses, masks = _inputs()
    combined = np.ones(len(frequencies), dtype=np.complex128)

    with pytest.raises(ValueError, match="unique indices"):
        diagnose_complex_summation(
            frequencies, responses, masks, combined, np.ones(len(frequencies), bool),
            emitter_indices=(0, 0),
        )
    with pytest.raises(ValueError, match="unique indices"):
        diagnose_complex_summation(
            frequencies, responses, masks, combined, np.ones(len(frequencies), bool),
            emitter_indices=(0, True),
        )

    assert A10D_SUMMATION_GROUPS == (
        ("cdt_stereo", (0, 1)),
        ("front_midbass_stereo", (2, 3)),
        ("rear_midbass_stereo", (4, 5)),
        ("subwoofer_plus_front_midbass", (2, 3, 6)),
        ("front_midbass_plus_cdt", (0, 1, 2, 3)),
    )



def test_unweighted_residual_preserves_single_contributor_band_mismatches():
    frequencies, responses, masks = _inputs()
    responses[0] = 1.0 + 0.0j
    responses[1, 32:] = 1.0 + 0.0j
    measured = responses[0] + responses[1]
    measured[:32] += 0.5

    result = diagnose_complex_summation(
        frequencies, responses, masks, measured, np.ones(len(frequencies), bool),
        emitter_indices=(0, 1),
    )

    assert result.status == "available"
    assert result.common_frequency_bin_count == len(frequencies)
    assert result.frequency_bin_count == len(frequencies) - 32
    assert result.unweighted_rms_complex_residual_fraction > 0.0
    assert result.weighted_rms_complex_residual_fraction == pytest.approx(0.0, abs=1e-14)


def test_complex_summation_metrics_are_stable_for_large_finite_amplitudes():
    frequencies, responses, masks = _inputs()
    responses[0] = 1.0e308 + 0.0j
    responses[1] = 1.0e308 + 0.0j
    measured = np.full(len(frequencies), 1.0e308 + 1.0e308j)

    result = diagnose_complex_summation(
        frequencies, responses, masks, measured, np.ones(len(frequencies), bool),
        emitter_indices=(0, 1),
    )

    assert result.status == "available"
    assert result.weighted_rms_complex_residual_fraction == pytest.approx(
        np.sqrt(0.5), rel=1e-12,
    )
    assert np.isfinite(result.unweighted_rms_complex_residual_fraction)
