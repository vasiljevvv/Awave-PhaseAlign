import numpy as np
import pytest

from awave_phasealign.signal_protocol import ComplexFrequencyResponse
from awave_phasealign.quality import (
    MeasurementSeries, assess_repeatability, assess_broadband_sweep_snr,
)
from awave_phasealign.signal_protocol import ProtocolConfig, build_protocol, SweepDeconvolution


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
    assert np.all(report.phase_consistency[report.valid_bins] <= 1.0)
    assert np.all(report.phase_consistency[report.valid_bins] >= 0.0)


def test_phase_consistency_is_clamped_to_its_mathematical_range():
    f = np.linspace(100.0, 1000.0, 32)
    for phase_deg in (18.0, 37.0, 123.4, -71.2):
        h = np.exp(1j * np.deg2rad(phase_deg)) * np.ones(len(f))
        report = assess_repeatability(
            [_response(h, frequencies=f) for _ in range(3)]
        )
        assert np.all(report.phase_consistency[report.valid_bins] <= 1.0)
        assert np.all(report.phase_consistency[report.valid_bins] >= 0.0)
        assert report.phase_std_p95_deg < 1e-5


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


def test_repeatability_gate_detects_narrowband_phase_instability_missed_by_global_p95():
    f = np.linspace(100.0, 10_000.0, 256)
    base = np.exp(-2j * np.pi * f * 8.0 / 48_000)
    disturbed = base.copy()
    # A narrow group of bins is corrupted in one repeat. Its contribution is
    # too small to move the global 95th percentile materially.
    disturbed[120:124] *= np.exp(1j * np.deg2rad(120.0))
    report = assess_repeatability(
        [_response(base, frequencies=f),
         _response(base, frequencies=f),
         _response(disturbed, frequencies=f)],
    )
    assert report.phase_std_p95_deg < 15.0
    assert report.phase_std_max_deg > 45.0
    assert not report.accepted
    assert any("localized" in reason for reason in report.reasons)


def test_repeatability_uses_common_valid_bins_and_masks_deep_nulls():
    f = np.linspace(100, 1000, 12)
    h = np.ones(len(f), dtype=np.complex128)
    # Only one repeat contains the deep null. Averaging the magnitude over a
    # long series would conceal it; the all-repeats floor must still mask it.
    responses = []
    for index in range(8):
        current = h.copy()
        if index == 6:
            current[5] = 1e-8 * np.exp(1j * 2.7)
        valid = np.ones(len(f), dtype=bool)
        if index == 3:
            valid[3] = False
        responses.append(_response(current, valid=valid, frequencies=f))
    report = assess_repeatability(responses)
    assert report.accepted
    assert not report.valid_bins[3]
    assert not report.valid_bins[5]
    assert np.isnan(report.magnitude_std_db[3])
    assert np.isnan(report.phase_std_deg[5])


def test_broadband_complex_noise_increases_repeatability_dispersion_monotonically():
    f = np.linspace(100.0, 12_000.0, 512)
    base = (0.7 + 0.2 * np.sin(f / 1800.0)) * np.exp(
        -2j * np.pi * f * 9.3 / 48_000
    )
    rng = np.random.default_rng(20261208)
    phase_spreads = []
    magnitude_spreads = []

    for noise_scale in (0.002, 0.02, 0.08):
        reports = []
        for _ in range(12):
            noise = noise_scale * (
                rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))
            ) / np.sqrt(2.0)
            reports.append(_response(base + noise, frequencies=f))
        report = assess_repeatability(reports)
        phase_spreads.append(report.phase_std_p95_deg)
        magnitude_spreads.append(report.magnitude_std_p95_db)

    assert phase_spreads[0] < phase_spreads[1] < phase_spreads[2]
    assert magnitude_spreads[0] < magnitude_spreads[1] < magnitude_spreads[2]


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
        assess_repeatability([a, a], max_phase_std_max_deg=0)
    with pytest.raises(ValueError):
        assess_repeatability([a, a], band_hz=(500, 100))


def _dummy_deconvolution(protocol, delay_samples=0):
    expected = protocol.sweep_start_sample + protocol.sweep_length_samples - 1
    return SweepDeconvolution(
        impulse_response=np.array([1.0]),
        reference_impulse_response=np.array([1.0]),
        ir_start_sample=expected + delay_samples,
        expected_linear_peak_sample=expected,
        detected_peak_sample=expected + delay_samples,
        peak_value=1.0,
        inverse_filter=np.array([1.0]),
        sweep_start_hz=protocol.sweep_start_frequency_hz,
        sweep_end_hz=protocol.sweep_end_frequency_hz,
        sample_rate=protocol.sample_rate,
    )


def test_broadband_sweep_snr_accepts_clean_capture_and_rejects_noisy_capture():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.5))
    rng = np.random.default_rng(42)
    n = protocol.stereo.shape[0] + 1000
    noise = rng.normal(0.0, 0.001, n)
    clean = noise.copy()
    start = protocol.sweep_start_sample
    count = protocol.sweep_length_samples
    clean[start:start + count] += 0.1 * np.sin(
        2 * np.pi * 1000 * np.arange(count) / protocol.sample_rate
    )
    good = assess_broadband_sweep_snr(
        clean, protocol, start, _dummy_deconvolution(protocol), min_snr_db=20.0
    )
    assert good.accepted
    assert good.snr_db > 30.0
    noisy = rng.normal(0.0, 0.005, n)
    noisy[start:start + count] += 0.01 * np.sin(
        2 * np.pi * 1000 * np.arange(count) / protocol.sample_rate
    )
    bad = assess_broadband_sweep_snr(
        noisy, protocol, start, _dummy_deconvolution(protocol), min_snr_db=20.0
    )
    assert not bad.accepted
    assert bad.snr_db < 20.0
    assert bad.reasons


def test_broadband_sweep_snr_rejects_when_quiet_windows_are_too_short():
    protocol = build_protocol(
        ProtocolConfig(sweep_duration_s=0.5, marker_gap_s=0.05, marker_post_gap_s=0.05)
    )
    recording = np.random.default_rng(9).normal(0, 0.001, protocol.stereo.shape[0] + 1000)
    report = assess_broadband_sweep_snr(
        recording, protocol, protocol.sweep_start_sample,
        _dummy_deconvolution(protocol), min_snr_db=10.0,
    )
    assert not report.accepted
    assert report.noise_sample_count == 0
    assert "insufficient quiet audio" in report.reasons[0]


def test_measurement_series_collects_required_repeats_before_assessment():
    f = np.linspace(100, 8000, 64)
    h = np.exp(-2j * np.pi * f * 7.5 / 48_000)
    series = MeasurementSeries("left_cdt", required_repeats=3)
    assert not series.complete
    assert series.remaining_repeats == 3
    series.add(_response(h, frequencies=f))
    series.add(_response(h, frequencies=f))
    assert not series.complete
    with pytest.raises(RuntimeError):
        series.assess()
    series.add(_response(h, frequencies=f))
    assert series.complete
    assert series.remaining_repeats == 0
    assert series.assess().accepted
    with pytest.raises(RuntimeError):
        series.add(_response(h, frequencies=f))


def test_measurement_series_rejects_mismatched_frequency_grid():
    a = _response(np.ones(16, dtype=np.complex128))
    b = _response(np.ones(16, dtype=np.complex128), frequencies=np.linspace(101, 1001, 16))
    series = MeasurementSeries("subwoofer", required_repeats=2)
    series.add(a)
    with pytest.raises(ValueError):
        series.add(b)


def test_ir_tail_diagnostic_reports_low_energy_for_decayed_response():
    from awave_phasealign.quality import assess_ir_tail

    ir = np.zeros(2000)
    ir[100] = 1.0
    ir[120:140] = np.linspace(0.1, 0.001, 20)
    deconvolution = SweepDeconvolution(
        impulse_response=ir,
        reference_impulse_response=ir.copy(),
        ir_start_sample=900.0,
        expected_linear_peak_sample=1000.0,
        detected_peak_sample=1000.0,
        peak_value=1.0,
        inverse_filter=np.ones(32),
        sweep_start_hz=20.0,
        sweep_end_hz=20_000.0,
        sample_rate=48_000,
    )
    report = assess_ir_tail(deconvolution)
    assert report.post_peak_sample_count == 1900
    assert report.tail_duration_s > 0
    assert report.tail_energy_fraction < 1e-8
    assert report.tail_peak_relative_db < -100.0


def test_ir_tail_diagnostic_detects_late_reflection_near_window_edge():
    from awave_phasealign.quality import assess_ir_tail

    ir = np.zeros(2000)
    ir[100] = 1.0
    ir[-10] = 0.5
    deconvolution = SweepDeconvolution(
        impulse_response=ir,
        reference_impulse_response=ir.copy(),
        ir_start_sample=900.0,
        expected_linear_peak_sample=1000.0,
        detected_peak_sample=1000.0,
        peak_value=1.0,
        inverse_filter=np.ones(32),
        sweep_start_hz=20.0,
        sweep_end_hz=20_000.0,
        sample_rate=48_000,
    )
    report = assess_ir_tail(deconvolution)
    assert report.tail_energy_fraction > 0.19
    assert report.tail_peak_relative_db < 0


def test_ir_tail_diagnostic_validates_window_and_peak():
    from awave_phasealign.quality import assess_ir_tail

    ir = np.zeros(64)
    ir[10] = 1.0
    base = SweepDeconvolution(
        impulse_response=ir,
        reference_impulse_response=ir.copy(),
        ir_start_sample=0.0,
        expected_linear_peak_sample=10.0,
        detected_peak_sample=10.0,
        peak_value=1.0,
        inverse_filter=np.ones(32),
        sweep_start_hz=20.0,
        sweep_end_hz=20_000.0,
        sample_rate=48_000,
    )
    with pytest.raises(ValueError):
        assess_ir_tail(base, tail_fraction=0)
    outside = SweepDeconvolution(
        impulse_response=ir,
        reference_impulse_response=ir.copy(),
        ir_start_sample=0.0,
        expected_linear_peak_sample=100.0,
        detected_peak_sample=100.0,
        peak_value=1.0,
        inverse_filter=np.ones(32),
        sweep_start_hz=20.0,
        sweep_end_hz=20_000.0,
        sample_rate=48_000,
    )
    with pytest.raises(ValueError):
        assess_ir_tail(outside)


def test_frequency_dependent_snr_accepts_clean_sweep_in_each_band():
    from awave_phasealign.quality import assess_frequency_dependent_snr

    protocol = build_protocol(ProtocolConfig(sweep_duration_s=1.0))
    recording = np.zeros(protocol.stereo.shape[0] + 2048, dtype=np.float64)
    start = protocol.sweep_start_sample
    count = protocol.sweep_length_samples
    recording[start:start + count] = protocol.stereo[
        start:start + count, 0
    ]
    report = assess_frequency_dependent_snr(
        recording, protocol, start, _dummy_deconvolution(protocol),
        bands_hz=((100.0, 200.0), (1000.0, 2000.0)),
        min_snr_db=15.0,
    )
    assert report.accepted
    assert len(report.bands) == 2
    assert all(band.accepted for band in report.bands)
    assert all(band.snr_db > 15.0 for band in report.bands)


def test_frequency_dependent_snr_rejects_only_the_contaminated_band():
    from awave_phasealign.quality import assess_frequency_dependent_snr

    protocol = build_protocol(ProtocolConfig(sweep_duration_s=1.0))
    recording = np.zeros(protocol.stereo.shape[0] + 2048, dtype=np.float64)
    start = protocol.sweep_start_sample
    count = protocol.sweep_length_samples
    recording[start:start + count] = protocol.stereo[start:start + count, 0]
    fs = protocol.sample_rate
    pre_gap = protocol.sweep_start_sample - protocol.marker_1_sample - protocol.marker_length_samples
    pre_start = max(0, start - pre_gap + int(0.025 * fs))
    pre_end = start - int(0.025 * fs)
    post_start = start + count + int(0.050 * fs)
    post_end = min(
        len(recording),
        start + count + protocol.marker_post_gap_samples - int(0.025 * fs),
    )
    for a, b in ((pre_start, pre_end), (post_start, post_end)):
        t = np.arange(b - a) / fs
        recording[a:b] += 0.2 * np.sin(2 * np.pi * 150.0 * t)
    report = assess_frequency_dependent_snr(
        recording, protocol, start, _dummy_deconvolution(protocol),
        bands_hz=((100.0, 200.0), (1000.0, 2000.0)),
        min_snr_db=15.0,
    )
    assert not report.accepted
    assert not report.bands[0].accepted
    assert report.bands[1].accepted


def test_frequency_dependent_snr_rejects_band_below_available_noise_resolution():
    from awave_phasealign.quality import assess_frequency_dependent_snr

    protocol = build_protocol(ProtocolConfig(
        sweep_duration_s=0.5, marker_gap_s=0.05, marker_post_gap_s=0.05
    ))
    recording = np.zeros(protocol.stereo.shape[0] + 256)
    start = protocol.sweep_start_sample
    count = protocol.sweep_length_samples
    recording[start:start + count] = protocol.stereo[start:start + count, 0]
    report = assess_frequency_dependent_snr(
        recording, protocol, start, _dummy_deconvolution(protocol),
        bands_hz=((20.0, 21.0),),
    )
    assert not report.accepted
    assert "quiet" in report.bands[0].reason



def test_frequency_dependent_snr_rejects_nonstationary_pre_post_noise():
    from awave_phasealign.quality import assess_frequency_dependent_snr

    protocol = build_protocol(ProtocolConfig(sweep_duration_s=1.0))
    rng = np.random.default_rng(2026)
    recording = np.zeros(protocol.stereo.shape[0] + 2048, dtype=np.float64)
    start = protocol.sweep_start_sample
    count = protocol.sweep_length_samples
    recording[start:start + count] = protocol.stereo[start:start + count, 0]
    fs = protocol.sample_rate
    pre_gap = protocol.sweep_start_sample - protocol.marker_1_sample - protocol.marker_length_samples
    pre_start = max(0, start - pre_gap + int(0.025 * fs))
    pre_end = start - int(0.025 * fs)
    post_start = start + count + int(0.050 * fs)
    post_end = min(
        len(recording),
        start + count + protocol.marker_post_gap_samples - int(0.025 * fs),
    )
    recording[pre_start:pre_end] += rng.normal(0.0, 0.001, pre_end - pre_start)
    recording[post_start:post_end] += rng.normal(0.0, 0.001, post_end - post_start)
    t = np.arange(pre_end - pre_start) / fs
    recording[pre_start:pre_end] += 0.05 * np.sin(2 * np.pi * 150.0 * t)

    report = assess_frequency_dependent_snr(
        recording, protocol, start, _dummy_deconvolution(protocol),
        bands_hz=((100.0, 200.0), (1000.0, 2000.0)),
        min_snr_db=15.0,
    )
    assert not report.accepted
    assert not report.bands[0].accepted
    assert report.bands[0].noise_spread_db is not None
    assert report.bands[0].noise_spread_db > 6.0
    assert "stationarity limit" in report.bands[0].reason
    assert report.bands[1].accepted


def test_frequency_dependent_snr_validates_noise_stationarity_limit():
    from awave_phasealign.quality import assess_frequency_dependent_snr

    protocol = build_protocol(ProtocolConfig(sweep_duration_s=1.0))
    recording = np.zeros(protocol.stereo.shape[0] + 2048, dtype=np.float64)
    start = protocol.sweep_start_sample
    recording[start:start + protocol.sweep_length_samples] = protocol.stereo[
        start:start + protocol.sweep_length_samples, 0
    ]
    with pytest.raises(ValueError):
        assess_frequency_dependent_snr(
            recording, protocol, start, _dummy_deconvolution(protocol),
            max_noise_spread_db=0.0,
        )



def test_frequency_dependent_snr_detects_stationary_colored_background():
    from awave_phasealign.quality import assess_frequency_dependent_snr

    protocol = build_protocol(ProtocolConfig(sweep_duration_s=1.0))
    rng = np.random.default_rng(77)
    recording = np.zeros(protocol.stereo.shape[0] + 2048, dtype=np.float64)
    start = protocol.sweep_start_sample
    count = protocol.sweep_length_samples
    recording[start:start + count] = protocol.stereo[start:start + count, 0]
    fs = protocol.sample_rate
    pre_gap = protocol.sweep_start_sample - protocol.marker_1_sample - protocol.marker_length_samples
    pre_start = max(0, start - pre_gap + int(0.025 * fs))
    pre_end = start - int(0.025 * fs)
    post_start = start + count + int(0.050 * fs)
    post_end = min(
        len(recording),
        start + count + protocol.marker_post_gap_samples - int(0.025 * fs),
    )

    def colored_noise(length):
        white = rng.normal(size=length)
        spectrum = np.fft.rfft(white)
        frequencies = np.fft.rfftfreq(length, d=1.0 / fs)
        spectrum /= np.sqrt(np.maximum(frequencies, 40.0))
        noise = np.fft.irfft(spectrum, n=length)
        return noise * (0.021 / max(float(np.std(noise)), 1e-12))

    recording[pre_start:pre_end] += colored_noise(pre_end - pre_start)
    recording[post_start:post_end] += colored_noise(post_end - post_start)
    report = assess_frequency_dependent_snr(
        recording, protocol, start, _dummy_deconvolution(protocol),
        bands_hz=((100.0, 200.0), (1000.0, 2000.0)),
        min_snr_db=15.0,
    )
    assert not report.accepted
    assert not report.bands[0].accepted
    assert report.bands[1].accepted
    assert report.bands[0].noise_spread_db is not None
    assert report.bands[0].noise_spread_db <= 6.0



def test_frequency_dependent_snr_rejects_when_only_one_quiet_window_is_usable():
    from awave_phasealign.quality import assess_frequency_dependent_snr

    protocol = build_protocol(ProtocolConfig(
        sweep_duration_s=1.0, marker_gap_s=0.05, marker_post_gap_s=0.75
    ))
    rng = np.random.default_rng(91)
    recording = np.zeros(protocol.stereo.shape[0] + 2048, dtype=np.float64)
    start = protocol.sweep_start_sample
    count = protocol.sweep_length_samples
    recording[start:start + count] = protocol.stereo[start:start + count, 0]
    post_start = start + count + int(0.050 * protocol.sample_rate)
    post_end = min(
        len(recording),
        start + count + protocol.marker_post_gap_samples
        - int(0.025 * protocol.sample_rate),
    )
    recording[post_start:post_end] += rng.normal(
        0.0, 0.001, post_end - post_start
    )
    report = assess_frequency_dependent_snr(
        recording, protocol, start, _dummy_deconvolution(protocol),
        bands_hz=((100.0, 200.0), (1000.0, 2000.0)),
    )
    assert not report.accepted
    assert all(not band.accepted for band in report.bands)
    assert all(band.noise_spread_db is None for band in report.bands)
    assert all("fewer than two usable quiet windows" in band.reason for band in report.bands)

def test_frequency_dependent_snr_detects_late_noise_change_inside_long_post_gap():
    from awave_phasealign.quality import assess_frequency_dependent_snr

    protocol = build_protocol(ProtocolConfig(sweep_duration_s=1.0))
    rng = np.random.default_rng(20261205)
    recording = np.zeros(protocol.stereo.shape[0] + 2048, dtype=np.float64)
    start = protocol.sweep_start_sample
    count = protocol.sweep_length_samples
    recording[start:start + count] = protocol.stereo[start:start + count, 0]
    fs = protocol.sample_rate
    pre_gap = protocol.sweep_start_sample - protocol.marker_1_sample - protocol.marker_length_samples
    pre_start = max(0, start - pre_gap + int(0.025 * fs))
    pre_end = start - int(0.025 * fs)
    post_start = start + count + int(0.050 * fs)
    post_end = min(
        len(recording),
        start + count + protocol.marker_post_gap_samples - int(0.025 * fs),
    )
    recording[pre_start:pre_end] += rng.normal(
        0.0, 0.001, pre_end - pre_start
    )
    recording[post_start:post_end] += rng.normal(
        0.0, 0.001, post_end - post_start
    )

    # The first equal-duration post segment remains quiet; interference starts
    # only in the final segment, which the previous first-slice check missed.
    segment_samples = pre_end - pre_start
    late_start = post_start + 2 * segment_samples
    late_end = min(post_end, late_start + segment_samples)
    t = np.arange(late_end - late_start) / fs
    recording[late_start:late_end] += 0.05 * np.sin(2 * np.pi * 150.0 * t)

    report = assess_frequency_dependent_snr(
        recording, protocol, start, _dummy_deconvolution(protocol),
        bands_hz=((100.0, 200.0), (1000.0, 2000.0)),
        min_snr_db=15.0,
    )
    assert not report.accepted
    assert not report.bands[0].accepted
    assert report.bands[0].noise_spread_db is not None
    assert report.bands[0].noise_spread_db > 6.0
    assert report.bands[1].accepted



def test_repeated_frf_gate_detects_narrowband_interference_present_only_during_one_sweep():
    from awave_phasealign.signal_protocol import compute_complex_frf_from_sweep

    protocol = build_protocol(ProtocolConfig(sweep_duration_s=1.0))
    start = protocol.sweep_start_sample
    sweep = protocol.stereo[start:start + protocol.sweep_length_samples, 0]
    recordings = []
    rng = np.random.default_rng(20261206)
    for repeat in range(3):
        recording = np.zeros(protocol.stereo.shape[0] + 2048, dtype=np.float64)
        recording[start:start + len(sweep)] = sweep
        # A narrowband external tone occurs during the second sweep only.
        # It is absent from both quiet windows, so the quiet-window SNR gate
        # cannot observe it directly.
        if repeat == 1:
            t = np.arange(len(sweep), dtype=np.float64) / protocol.sample_rate
            recording[start:start + len(sweep)] += (
                0.08 * np.sin(2.0 * np.pi * 150.0 * t + 0.37)
            )
        # Add tiny independent broadband noise so this is not a zero-noise
        # idealization; it is deliberately far below the injected tone.
        recording += rng.normal(0.0, 1e-6, len(recording))
        recordings.append(compute_complex_frf_from_sweep(
            recording,
            sweep,
            float(start),
            sample_rate=protocol.sample_rate,
            pre_s=0.075,
            post_s=0.500,
            sweep_start_hz=protocol.sweep_start_frequency_hz,
            sweep_end_hz=protocol.sweep_end_frequency_hz,
        ))

    report = assess_repeatability(recordings)
    assert not report.accepted
    assert report.measurement_count == 3
    assert (
        report.phase_std_max_deg > 45.0
        or report.magnitude_std_p95_db > 1.0
    )
    assert any("spread" in reason or "localized" in reason for reason in report.reasons)


def test_alternating_sweep_polarity_exposes_repeatable_coherent_tone():
    """Polarity coding can decorrelate an additive tone from the measured FRF."""
    from awave_phasealign.signal_protocol import compute_complex_frf_from_sweep

    protocol = build_protocol(ProtocolConfig(sweep_duration_s=1.0))
    start = protocol.sweep_start_sample
    sweep = protocol.stereo[start:start + protocol.sweep_length_samples, 0]
    time = np.arange(len(sweep), dtype=np.float64) / protocol.sample_rate
    tone = 0.08 * np.sin(2.0 * np.pi * 150.0 * time + 0.37)

    uncoded = []
    coded = []
    for polarity in (1.0, 1.0, 1.0):
        recording = np.zeros(protocol.stereo.shape[0] + 2048)
        recording[start:start + len(sweep)] = polarity * sweep + tone
        uncoded.append(compute_complex_frf_from_sweep(
            recording, polarity * sweep, float(start),
            sample_rate=protocol.sample_rate, pre_s=0.075, post_s=0.500,
            sweep_start_hz=protocol.sweep_start_frequency_hz,
            sweep_end_hz=protocol.sweep_end_frequency_hz,
        ))

    for polarity in (1.0, -1.0, 1.0):
        recording = np.zeros(protocol.stereo.shape[0] + 2048)
        recording[start:start + len(sweep)] = polarity * sweep + tone
        coded.append(compute_complex_frf_from_sweep(
            recording, polarity * sweep, float(start),
            sample_rate=protocol.sample_rate, pre_s=0.075, post_s=0.500,
            sweep_start_hz=protocol.sweep_start_frequency_hz,
            sweep_end_hz=protocol.sweep_end_frequency_hz,
        ))

    uncoded_report = assess_repeatability(uncoded)
    coded_report = assess_repeatability(coded)
    assert uncoded_report.accepted
    assert not coded_report.accepted
    assert (
        coded_report.phase_std_max_deg > 45.0
        or coded_report.magnitude_std_p95_db > 1.0
    )


def test_colored_in_sweep_tone_reduces_phase_repeatability_and_is_seen_by_band_snr():
    from awave_phasealign.signal_protocol import compute_complex_frf_from_sweep
    from awave_phasealign.quality import assess_frequency_dependent_snr

    protocol = build_protocol(ProtocolConfig(
        sweep_duration_s=1.5, marker_gap_s=0.1, marker_post_gap_s=0.75,
        sweep_start_hz=30.0, sweep_end_hz=18_000.0,
    ))
    fs = protocol.sample_rate
    sweep_start = protocol.sweep_start_sample
    sweep = protocol.stereo[
        sweep_start:sweep_start + protocol.sweep_length_samples, 0
    ]
    impulse = np.zeros(int(0.012 * fs) + 1, dtype=np.float64)
    impulse[-1] = 0.7
    clean_output = np.convolve(protocol.stereo[:, 0], impulse)
    pad = int(0.1 * fs)
    clean_output = np.pad(clean_output, (pad, 4096))
    sweep_start_capture = sweep_start + pad
    deconvolution = _dummy_deconvolution(protocol, delay_samples=len(impulse) - 1)
    rng = np.random.default_rng(20261206)
    responses = []
    low_band_reports = []

    for _ in range(8):
        capture = clean_output.copy()
        phase = rng.uniform(-np.pi, np.pi)
        time = np.arange(len(capture), dtype=np.float64) / fs
        # A narrowband additive component present during the sweep as well as
        # the quiet gaps. Its random phase changes between repeated captures.
        capture += 0.12 * np.sin(2.0 * np.pi * 150.0 * time + phase)
        report = assess_frequency_dependent_snr(
            capture, protocol, sweep_start_capture, deconvolution,
            bands_hz=((100.0, 200.0), (1000.0, 2000.0)),
            min_snr_db=15.0,
        )
        low_band_reports.append(report.bands[0])
        frf = compute_complex_frf_from_sweep(
            capture, sweep, sweep_start_capture,
            sample_rate=fs, pre_s=0.075, post_s=0.500,
            sweep_start_hz=30.0, sweep_end_hz=18_000.0,
            fft_length=131_072,
        )
        responses.append(frf)

    repeatability = assess_repeatability(
        responses, band_hz=(130.0, 170.0),
        min_relative_magnitude_db=-60.0,
    )
    assert all(not band.accepted for band in low_band_reports)
    assert all(band.snr_db < 15.0 for band in low_band_reports)
    assert not repeatability.accepted
    assert repeatability.phase_std_max_deg > 45.0



def test_monte_carlo_phase_repeatability_degrades_with_in_sweep_tone_level():
    """A stronger random-phase in-sweep tone must increase FRF phase spread."""
    from awave_phasealign.signal_protocol import compute_complex_frf_from_sweep
    from awave_phasealign.quality import assess_frequency_dependent_snr

    protocol = build_protocol(ProtocolConfig(
        sweep_duration_s=1.5, marker_gap_s=0.1, marker_post_gap_s=0.75,
        sweep_start_hz=30.0, sweep_end_hz=18_000.0,
    ))
    fs = protocol.sample_rate
    sweep_start = protocol.sweep_start_sample
    sweep = protocol.stereo[
        sweep_start:sweep_start + protocol.sweep_length_samples, 0
    ]
    impulse = np.zeros(int(0.012 * fs) + 1, dtype=np.float64)
    impulse[-1] = 0.7
    clean_output = np.convolve(protocol.stereo[:, 0], impulse)
    pad = int(0.1 * fs)
    clean_output = np.pad(clean_output, (pad, 4096))
    sweep_start_capture = sweep_start + pad
    deconvolution = _dummy_deconvolution(protocol, delay_samples=len(impulse) - 1)
    rng = np.random.default_rng(20261207)
    time = np.arange(len(clean_output), dtype=np.float64) / fs
    results = []

    for tone_amplitude in (0.02, 0.12):
        responses = []
        low_band_snr = []
        for _ in range(8):
            capture = clean_output.copy()
            phase = rng.uniform(-np.pi, np.pi)
            capture += tone_amplitude * np.sin(
                2.0 * np.pi * 150.0 * time + phase
            )
            snr = assess_frequency_dependent_snr(
                capture, protocol, sweep_start_capture, deconvolution,
                bands_hz=((100.0, 200.0), (1000.0, 2000.0)),
                min_snr_db=15.0,
            )
            low_band_snr.append(snr.bands[0].snr_db)
            responses.append(compute_complex_frf_from_sweep(
                capture, sweep, sweep_start_capture,
                sample_rate=fs, pre_s=0.075, post_s=0.500,
                sweep_start_hz=30.0, sweep_end_hz=18_000.0,
                fft_length=131_072,
            ))
        repeatability = assess_repeatability(
            responses, band_hz=(130.0, 170.0),
            min_relative_magnitude_db=-60.0,
        )
        results.append((
            float(np.median(low_band_snr)),
            repeatability.phase_std_p95_deg,
        ))

    low_interference, high_interference = results
    assert high_interference[0] < low_interference[0] - 8.0
    assert high_interference[1] > low_interference[1] + 5.0



@pytest.mark.parametrize("changes, message", [
    ({"sample_rate": 44_100}, "sample rates must match"),
    ({"sweep_start_hz": 25.0}, "sweep band does not match"),
    ({"sweep_end_hz": 19_000.0}, "sweep band does not match"),
    ({"detected_peak_sample": float("nan")}, "peak positions must be finite"),
    ({"expected_linear_peak_sample": float("inf")}, "peak positions must be finite"),
])
def test_frequency_dependent_snr_rejects_incompatible_deconvolution_metadata(changes, message):
    from dataclasses import replace
    from awave_phasealign.quality import assess_frequency_dependent_snr

    protocol = build_protocol(ProtocolConfig(sweep_duration_s=1.0))
    recording = np.zeros(protocol.stereo.shape[0] + 2048, dtype=np.float64)
    start = protocol.sweep_start_sample
    recording[start:start + protocol.sweep_length_samples] = protocol.stereo[
        start:start + protocol.sweep_length_samples, 0
    ]
    deconvolution = replace(_dummy_deconvolution(protocol), **changes)

    with pytest.raises(ValueError, match=message):
        assess_frequency_dependent_snr(
            recording, protocol, start, deconvolution,
            bands_hz=((100.0, 200.0),),
        )
