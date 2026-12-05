import numpy as np
import pytest

from awave_phasealign.excitation import (
    ProbeSpec,
    generate_probe,
    generate_timing_marker,
)


def test_log_probe_has_exact_length_level_and_repeatable_samples():
    spec = ProbeSpec(
        sample_rate=48_000, duration_s=2.375,
        low_hz=250.0, high_hz=8_000.0,
        peak_level_dbfs=-24.0, sweep="log", fade_duration_s=0.015,
    )
    first = generate_probe(spec)
    second = generate_probe(spec)
    assert len(first.samples) == round(spec.duration_s * spec.sample_rate)
    assert first.duration_s == len(first.samples) / spec.sample_rate
    assert np.array_equal(first.samples, second.samples)
    assert first.peak_level_dbfs == pytest.approx(-24.0, abs=1e-10)
    assert first.rms_dbfs < first.peak_level_dbfs
    assert first.crest_factor_db > 0
    assert np.all(np.isfinite(first.samples))
    assert np.max(np.abs(first.samples)) < 1.0


def test_linear_probe_is_edge_tapered_dc_free_and_immutable():
    probe = generate_probe(ProbeSpec(
        sample_rate=48_000, duration_s=1.0,
        low_hz=500.0, high_hz=6_000.0,
        peak_level_dbfs=-18.0, sweep="linear", fade_duration_s=0.025,
    ))
    assert probe.samples[0] == 0.0
    assert probe.samples[-1] == 0.0
    assert abs(float(np.mean(probe.samples))) < 1e-4
    assert np.max(np.abs(np.diff(probe.samples))) < 0.5
    with pytest.raises(ValueError):
        probe.samples[0] = 0.5
    with pytest.raises(ValueError):
        probe.samples.setflags(write=True)


def test_probe_spectral_energy_is_concentrated_inside_requested_band():
    probe = generate_probe(ProbeSpec(
        sample_rate=48_000, duration_s=3.0,
        low_hz=300.0, high_hz=6_000.0,
        peak_level_dbfs=-24.0, sweep="log", fade_duration_s=0.020,
    ))
    spectrum = np.fft.rfft(probe.samples)
    frequencies = np.fft.rfftfreq(len(probe.samples), 1 / probe.sample_rate)
    power = np.square(np.abs(spectrum))
    total = float(np.sum(power))
    outside = float(np.sum(power[(frequencies < 240.0) | (frequencies > 7_200.0)]))
    # Finite-duration sweeps have sidelobes; this is a practical containment
    # regression bound, not a claim of brick-wall spectral confinement.
    assert outside / total < 0.01


def test_timing_marker_uses_requested_band_and_peak_level():
    marker = generate_timing_marker(
        sample_rate=48_000, duration_s=0.025,
        low_hz=3_600.0, high_hz=5_000.0,
        peak_level_dbfs=-15.0,
    )
    assert len(marker.samples) == 1_200
    assert marker.samples[0] == 0.0
    assert marker.samples[-1] == 0.0
    assert marker.peak_level_dbfs == pytest.approx(-15.0, abs=1e-10)
    assert marker.sweep == "linear"


@pytest.mark.parametrize("spec", [
    ProbeSpec(48_000, 1.0, 0.0, 1_000.0),
    ProbeSpec(48_000, 1.0, 1_000.0, 24_000.0),
    ProbeSpec(48_000, 1.0, 1_000.0, 500.0),
    ProbeSpec(48_000, 0.0, 100.0, 1_000.0),
    ProbeSpec(48_000, 1.0, 100.0, 1_000.0, peak_level_dbfs=1.0),
    ProbeSpec(48_000, 1.0, 100.0, 1_000.0, sweep="quadratic"),
    ProbeSpec(48_000, 1.0, 100.0, 1_000.0, fade_duration_s=0.6),
])
def test_probe_rejects_invalid_specifications(spec):
    with pytest.raises(ValueError):
        generate_probe(spec)


def test_timing_marker_rejects_too_short_duration():
    with pytest.raises(ValueError):
        generate_timing_marker(
            sample_rate=48_000, duration_s=0.0001,
            low_hz=3_600.0, high_hz=5_000.0,
        )



@pytest.mark.parametrize("kwargs", [
    {"sample_rate": True, "duration_s": 0.025, "low_hz": 3600.0, "high_hz": 5000.0},
    {"sample_rate": 48_000, "duration_s": 0.025, "low_hz": 5000.0, "high_hz": 3600.0},
    {"sample_rate": 48_000, "duration_s": float("nan"), "low_hz": 3600.0, "high_hz": 5000.0},
])
def test_timing_marker_rejects_invalid_parameters(kwargs):
    with pytest.raises((ValueError, TypeError)):
        generate_timing_marker(**kwargs)



@pytest.mark.parametrize("field,value", [
    ("duration_s", True),
    ("low_hz", "100"),
    ("high_hz", False),
    ("peak_level_dbfs", "-18"),
    ("fade_duration_s", True),
])
def test_probe_rejects_non_numeric_or_boolean_fields(field, value):
    values = {
        "sample_rate": 48_000,
        "duration_s": 1.0,
        "low_hz": 100.0,
        "high_hz": 1_000.0,
        "peak_level_dbfs": -36.0,
        "sweep": "log",
        "fade_duration_s": 0.020,
    }
    values[field] = value
    with pytest.raises(ValueError):
        generate_probe(ProbeSpec(**values))



def test_probe_rejects_duration_with_too_few_low_frequency_cycles():
    with pytest.raises(ValueError, match="three cycles"):
        generate_probe(ProbeSpec(
            sample_rate=48_000, duration_s=0.1,
            low_hz=20.0, high_hz=200.0,
            peak_level_dbfs=-30.0,
        ))
