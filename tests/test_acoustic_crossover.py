import numpy as np
import pytest

from awave_phasealign.acoustic_crossover import (
    AcousticCrossoverConfig,
    AcousticFilter,
    acoustic_crossover_system_fingerprint,
    diagnose_acoustic_crossover_trends,
)


def test_hpf_and_lpf_directional_trends_are_reported_without_slope_fitting():
    frequencies = np.geomspace(20.0, 20000.0, 600)
    cutoff = 1000.0
    hpf_db = 20.0 * np.log10(np.minimum(1.0, frequencies / cutoff))
    lpf_db = 20.0 * np.log10(np.minimum(1.0, cutoff / frequencies))
    magnitude_db = np.zeros((7, len(frequencies)), dtype=np.float64)
    magnitude_db[0] = hpf_db
    magnitude_db[1] = lpf_db
    masks = np.ones_like(magnitude_db, dtype=bool)
    configs = [AcousticCrossoverConfig() for _ in range(7)]
    configs[0] = AcousticCrossoverConfig(hpf=AcousticFilter(cutoff, "LR", 24.0))
    configs[1] = AcousticCrossoverConfig(lpf=AcousticFilter(cutoff, "Butterworth", 12.0))

    diagnostics = diagnose_acoustic_crossover_trends(
        frequencies, magnitude_db, masks, configs,
    )

    assert len(diagnostics) == 2
    assert diagnostics[0].filter_kind == "HPF"
    assert diagnostics[0].status == "trend_supports_declared_filter"
    assert diagnostics[0].expected_direction_delta_db > 0.0
    assert diagnostics[1].filter_kind == "LPF"
    assert diagnostics[1].status == "trend_supports_declared_filter"
    assert diagnostics[1].expected_direction_delta_db > 0.0


def test_opposing_measured_trend_is_flagged_for_review():
    frequencies = np.geomspace(20.0, 20000.0, 600)
    cutoff = 1000.0
    rising_db = 20.0 * np.log10(np.minimum(1.0, frequencies / cutoff))
    magnitude_db = np.zeros((7, len(frequencies)), dtype=np.float64)
    magnitude_db[4] = rising_db
    masks = np.ones_like(magnitude_db, dtype=bool)
    configs = [AcousticCrossoverConfig() for _ in range(7)]
    configs[4] = AcousticCrossoverConfig(lpf=AcousticFilter(cutoff, "LR", 24.0))

    diagnostic = diagnose_acoustic_crossover_trends(
        frequencies, magnitude_db, masks, configs,
    )[0]

    assert diagnostic.status == "trend_opposes_declared_filter"
    assert diagnostic.expected_direction_delta_db < 0.0


def test_invalid_flanks_are_reported_as_insufficient_data_not_as_failure():
    frequencies = np.geomspace(700.0, 1400.0, 80)
    magnitude_db = np.zeros((7, len(frequencies)), dtype=np.float64)
    masks = np.ones_like(magnitude_db, dtype=bool)
    configs = [AcousticCrossoverConfig() for _ in range(7)]
    configs[0] = AcousticCrossoverConfig(hpf=AcousticFilter(1000.0, "LR", 24.0))

    diagnostic = diagnose_acoustic_crossover_trends(
        frequencies, magnitude_db, masks, configs,
    )[0]

    assert diagnostic.status == "insufficient_data"
    assert diagnostic.expected_direction_delta_db is None


def test_system_crossover_fingerprint_is_ordered_and_sensitive_to_filter_edits():
    off = AcousticCrossoverConfig()
    hpf = AcousticCrossoverConfig(hpf=AcousticFilter(400.0, "LR", 24.0))
    configs = [off] * 7

    original = acoustic_crossover_system_fingerprint(configs)
    changed = acoustic_crossover_system_fingerprint([hpf, *configs[1:]])
    reordered = acoustic_crossover_system_fingerprint([*configs[1:], hpf])

    assert original != changed
    assert changed != reordered
    with pytest.raises(ValueError, match="exactly seven"):
        acoustic_crossover_system_fingerprint(configs[:6])
