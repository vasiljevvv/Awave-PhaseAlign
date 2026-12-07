import numpy as np
import pytest

from awave_phasealign.summation_context import (
    SummationMeasurementContext, frequency_grid_fingerprint,
)
from awave_phasealign.summation_diagnostics import (
    A10D_SUMMATION_GROUPS,
    diagnose_complex_summation,
)


def _contexts(**changes):
    values = dict(
        system_context_fingerprint="system-v1",
        microphone_position_fingerprint="mic-seat-fixed-v1",
        reference_path_fingerprint="right-cdt-reference-v1",
        timebase_reference_fingerprint="dual-marker-drift-corrected-v1",
        dsp_state_fingerprint="dsp-state-after-manual-entry-v1",
        playback_level_reference_fingerprint="fixed-level-calibration-v1",
        playback_level_dbfs=-36.0,
        signal_chain_fingerprint="usb-mic-and-playback-chain-v1",
        frequency_grid_fingerprint=frequency_grid_fingerprint(np.geomspace(25.0, 18000.0, 64)),
    )
    values.update(changes)
    return SummationMeasurementContext(**values)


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
        emitter_indices=(0, 1), individual_context=_contexts(), group_context=_contexts(),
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
        emitter_indices=(0, 1, 2, 3), individual_context=_contexts(), group_context=_contexts(),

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
        emitter_indices=(2, 3), individual_context=_contexts(), group_context=_contexts(),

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
            individual_context=_contexts(), group_context=_contexts(),
    )

    assert result.frequency_bin_count == len(frequencies) - 20
    assert result.status == "available"

    masks[1] = False
    unavailable = diagnose_complex_summation(
        frequencies, responses, masks, combined, combined_mask,
        emitter_indices=(0, 1),
            individual_context=_contexts(), group_context=_contexts(),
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
            individual_context=_contexts(), group_context=_contexts(),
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
            individual_context=_contexts(), group_context=_contexts(),
        )
    with pytest.raises(ValueError, match="unique indices"):
        diagnose_complex_summation(
            frequencies, responses, masks, combined, np.ones(len(frequencies), bool),
            emitter_indices=(0, True),
            individual_context=_contexts(), group_context=_contexts(),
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
            individual_context=_contexts(), group_context=_contexts(),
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
            individual_context=_contexts(), group_context=_contexts(),
    )

    assert result.status == "available"
    assert result.weighted_rms_complex_residual_fraction == pytest.approx(
        np.sqrt(0.5), rel=1e-12,
    )
    assert np.isfinite(result.unweighted_rms_complex_residual_fraction)



def test_summation_rejects_mismatched_microphone_position_context():
    frequencies, responses, masks = _inputs()
    measured = responses[0] + responses[1]
    with pytest.raises(ValueError, match="microphone_position_fingerprint"):
        diagnose_complex_summation(
            frequencies, responses, masks, measured, np.ones(len(frequencies), bool),
            emitter_indices=(0, 1),
            individual_context=_contexts(),
            group_context=_contexts(microphone_position_fingerprint="mic-seat-moved-v1"),
        )


def test_summation_rejects_changed_dsp_or_playback_context():
    frequencies, responses, masks = _inputs()
    measured = responses[0] + responses[1]
    for field, value in (
        ("dsp_state_fingerprint", "dsp-state-changed-v1"),
        ("playback_level_reference_fingerprint", "level-changed-v1"),
        ("reference_path_fingerprint", "reference-path-changed-v1"),
        ("timebase_reference_fingerprint", "different-marker-or-clock-correction-v1"),
        ("playback_level_dbfs", -33.0),
    ):
        with pytest.raises(ValueError, match=field):
            diagnose_complex_summation(
                frequencies, responses, masks, measured, np.ones(len(frequencies), bool),
                emitter_indices=(0, 1),
                individual_context=_contexts(),
                group_context=_contexts(**{field: value}),
            )


def test_summation_context_fingerprint_is_stable_and_sensitive_to_grid_identity():
    first = _contexts()
    same = _contexts()
    changed = _contexts(frequency_grid_fingerprint="different-grid-same-bin-count-v1")
    assert first.fingerprint() == same.fingerprint()
    assert first.fingerprint() != changed.fingerprint()



def test_summation_context_frequency_grid_must_match_actual_array():
    frequencies, responses, masks = _inputs()
    measured = responses[0] + responses[1]
    altered_grid = frequencies.copy()
    altered_grid[-1] += 1.0
    with pytest.raises(ValueError, match="does not match frequency_hz"):
        diagnose_complex_summation(
            altered_grid, responses, masks, measured, np.ones(len(frequencies), bool),
            emitter_indices=(0, 1),
            individual_context=_contexts(),
            group_context=_contexts(),
        )


def test_summation_context_rejects_invalid_playback_level():
    with pytest.raises(ValueError, match="playback_level_dbfs"):
        _contexts(playback_level_dbfs=0.1)


def test_complex_magnitude_scaling_handles_finite_components_near_float_max():
    frequencies, responses, masks = _inputs()
    responses[0] = 1.7e308 + 1.7e308j
    responses[1] = 1.7e308 + 1.7e308j
    measured = np.full(len(frequencies), 1.7e308 + 1.7e308j)

    result = diagnose_complex_summation(
        frequencies, responses, masks, measured, np.ones(len(frequencies), bool),
        emitter_indices=(0, 1),
        individual_context=_contexts(),
        group_context=_contexts(),
    )

    assert result.status == "available"
    assert np.isfinite(result.weighted_rms_complex_residual_fraction)
    assert result.weighted_rms_complex_residual_fraction == pytest.approx(0.5, rel=1e-12)



def test_summation_context_canonicalizes_integer_and_float_playback_levels():
    integer_level = _contexts(playback_level_dbfs=-36)
    float_level = _contexts(playback_level_dbfs=-36.0)
    assert integer_level.playback_level_dbfs == -36.0
    assert integer_level.fingerprint() == float_level.fingerprint()


def test_measured_microphone_repositioning_within_tolerance_is_compatible():
    from awave_phasealign.summation_context import require_compatible_summation_contexts
    reference = _contexts(microphone_position_offset_mm=(0.0, 0.0, 0.0), microphone_position_orientation_deg=(0.0, 0.0, 0.0))
    resumed = _contexts(microphone_position_offset_mm=(6.0, 4.0, 0.0), microphone_position_orientation_deg=(1.0, -2.0, 0.5))
    assert require_compatible_summation_contexts(reference, resumed) == reference.fingerprint()


def test_measured_microphone_repositioning_outside_tolerance_is_rejected():
    from awave_phasealign.summation_context import require_compatible_summation_contexts
    reference = _contexts(microphone_position_offset_mm=(0.0, 0.0, 0.0), microphone_position_orientation_deg=(0.0, 0.0, 0.0))
    resumed = _contexts(microphone_position_offset_mm=(11.0, 0.0, 0.0), microphone_position_orientation_deg=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="shifted 11.0 mm"):
        require_compatible_summation_contexts(reference, resumed)


def test_microphone_orientation_tolerance_is_enforced():
    from awave_phasealign.summation_context import require_compatible_summation_contexts
    reference = _contexts(microphone_position_offset_mm=(0.0, 0.0, 0.0), microphone_position_orientation_deg=(0.0, 0.0, 0.0))
    resumed = _contexts(microphone_position_offset_mm=(0.0, 0.0, 0.0), microphone_position_orientation_deg=(0.0, 4.0, 0.0))
    with pytest.raises(ValueError, match="orientation changed 4.0"):
        require_compatible_summation_contexts(reference, resumed)


def test_microphone_position_offset_and_orientation_must_be_paired():
    with pytest.raises(ValueError, match="must be supplied together"):
        _contexts(microphone_position_offset_mm=(0.0, 0.0, 0.0))
