from dataclasses import replace
import numpy as np
import pytest
from awave_phasealign.signal_protocol import (
    ProtocolConfig, build_protocol, detect_two_markers, estimate_clock_drift, analyze_capture,
    resample_to_playback_clock, resample_nominal_sample_rate, assess_capture_quality, deconvolve_log_sweep, compute_complex_frf,
    estimate_sweep_start_sample, MarkerDetection, _sample_fractional_positions,
    _refine_marker_pair_separation, compute_complex_frf_from_sweep,
    _fft_full_convolution, _unwrap_phase_by_valid_runs,
    _apply_additional_frf_validity_mask, ComplexFrequencyResponse,
    _both_marker_fits_improved,
)
from awave_phasealign.workflow import MeasurementWorkflow, MeasurementState
from awave_phasealign.quality import assess_ess_harmonic_levels


def _fixture_capture(ratio=1.00035, noise=0.002):
    cfg = ProtocolConfig(sweep_duration_s=5.5, marker_gap_s=0.1)
    protocol = build_protocol(cfg)
    marker = protocol.stereo[
        protocol.marker_1_sample:protocol.marker_1_sample + protocol.marker_length_samples, 1
    ]
    source_idx = np.arange(int(protocol.stereo.shape[0] * ratio)) / ratio
    source_idx = np.minimum(source_idx, protocol.stereo.shape[0] - 1)
    mono = np.interp(
        source_idx, np.arange(protocol.stereo.shape[0]),
        protocol.stereo[:, 1] + protocol.stereo[:, 0],
    )
    mono += np.random.default_rng(42).normal(0, noise, mono.size)
    return protocol, marker, np.pad(mono, (137, 0))


def test_protocol_layout_and_reference_markers():
    p = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    assert p.stereo.shape[1] == 2
    assert p.marker_1_sample > 0
    assert np.count_nonzero(p.stereo[:p.marker_1_sample]) == 0
    assert p.marker_2_sample > p.sweep_start_sample
    assert np.max(np.abs(p.stereo)) < 1
    marker_slice = slice(p.marker_1_sample, p.marker_1_sample + p.marker_length_samples)
    assert np.count_nonzero(p.stereo[marker_slice, 0]) == 0
    assert np.count_nonzero(p.stereo[marker_slice, 1]) > 0


def test_fractional_marker_position_maps_to_sweep_start():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker = MarkerDetection((protocol.marker_1_sample + 137.375) * 1.0008, 0.98)
    estimated = estimate_sweep_start_sample(marker, protocol, clock_ratio=1.0008)
    assert abs(estimated - (protocol.sweep_start_sample + 137.375)) < 1e-9


def test_marker_pair_refinement_does_not_subtract_fractional_offset_twice():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker = protocol.stereo[
        protocol.marker_1_sample:protocol.marker_1_sample + protocol.marker_length_samples, 1
    ]
    recording = np.zeros(7000)
    padded = np.pad(marker, (100, 100))
    for position in (1000.25, 5000.65):
        segment_start = int(np.floor(position)) - 50
        segment_indices = np.arange(segment_start, segment_start + len(marker) + 100)
        segment = _sample_fractional_positions(
            padded, segment_indices.astype(np.float64) - position + 100
        )
        recording[segment_start:segment_start + len(segment)] += segment
    corrected_second, similarity = _refine_marker_pair_separation(
        recording, 1000.25, 5000.65, len(marker)
    )
    assert similarity > 0.20
    assert abs((corrected_second - 1000.25) - 4000.4) < 0.08


def test_right_reference_measurement_routes_sweep_to_right_output():
    p = build_protocol(ProtocolConfig(sweep_duration_s=0.3), sweep_channel="right")
    sweep_slice = slice(p.sweep_start_sample, p.marker_2_sample)
    assert np.count_nonzero(p.stereo[sweep_slice, 0]) == 0
    assert np.count_nonzero(p.stereo[sweep_slice, 1]) > 0


def test_marker_detector_ignores_fft_roundoff_in_silent_windows():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker = protocol.stereo[
        protocol.marker_1_sample:protocol.marker_1_sample + protocol.marker_length_samples, 1
    ]
    recording = np.zeros(9000)
    first_position = 2200
    second_position = 6200
    recording[first_position:first_position + len(marker)] = marker
    recording[second_position:second_position + len(marker)] = marker
    detected = detect_two_markers(
        recording, marker,
        expected_separation_samples=second_position - first_position,
        expected_first_marker_sample=first_position,
        first_marker_search_radius_samples=1000,
    )
    assert abs(detected[0].sample_position - first_position) < 0.02
    assert abs(detected[1].sample_position - second_position) < 0.02


def test_marker_detector_recovers_fractional_absolute_arrival_after_delayed_reference_path():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker_path = np.zeros(256, dtype=np.float64)
    marker_path[120] = 0.8
    playback = np.convolve(protocol.stereo[:, 1], marker_path)
    playback = np.pad(playback, (500, 1200))
    capture_offset = 0.375
    recording = _sample_fractional_positions(
        playback,
        np.arange(len(playback), dtype=np.float64) - capture_offset,
    )
    detected = detect_two_markers(
        recording,
        protocol.stereo[
            protocol.marker_1_sample:
            protocol.marker_1_sample + protocol.marker_length_samples, 1
        ],
        expected_separation_samples=protocol.marker_separation_samples,
        expected_first_marker_sample=protocol.marker_1_sample,
        first_marker_search_radius_samples=2_000,
        max_separation_error_ppm=100,
    )
    expected_first = 500 + protocol.marker_1_sample + 120 + capture_offset
    assert abs(detected[0].sample_position - expected_first) < 0.05
    assert abs(detected[1].sample_position - (
        expected_first + protocol.marker_separation_samples
    )) < 0.05


def test_marker_detection_and_clock_drift_estimation():
    p, marker, capture = _fixture_capture()
    markers = detect_two_markers(
        capture, marker, expected_separation_samples=p.marker_separation_samples,
        expected_first_marker_sample=p.marker_1_sample, first_marker_search_radius_samples=6_000,
    )
    estimate = estimate_clock_drift(markers, p.marker_separation_samples)
    assert abs(estimate.drift_ppm - 350) < 50


def test_windowed_sinc_resampling_compensates_clock_scale_and_preserves_phase():
    sample_rate = 48_000
    ratio = 1.0008
    source_n = 80_000
    source_t = np.arange(source_n) / (ratio * sample_rate)
    captured = np.sin(2 * np.pi * 10_000 * source_t)
    corrected = resample_to_playback_clock(captured, ratio)
    target_t = np.arange(len(corrected)) / sample_rate
    expected = np.sin(2 * np.pi * 10_000 * target_t)
    interior = slice(100, -100)
    assert abs(len(corrected) - round(source_n / ratio)) <= 1
    assert np.sqrt(np.mean((corrected[interior] - expected[interior]) ** 2)) < 1e-4


def test_windowed_sinc_resampler_validates_parameters_and_identity_path():
    x = np.random.default_rng(7).normal(size=1024)
    assert np.array_equal(resample_to_playback_clock(x, 1.0), x)
    with pytest.raises(ValueError):
        resample_to_playback_clock(x, 1.0, half_length=4)
    with pytest.raises(ValueError):
        resample_to_playback_clock(x, 0.0)


def test_log_sweep_deconvolution_recovers_known_linear_ir():
    sample_rate = 48_000
    duration = 1.5
    start_hz, end_hz = 30.0, 18_000.0
    config = ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=duration,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    )
    protocol = build_protocol(config)
    sweep_n = round(duration * sample_rate)
    excitation = protocol.stereo[
        protocol.sweep_start_sample:protocol.sweep_start_sample + sweep_n, 0
    ]
    system_ir = np.zeros(512)
    system_ir[120] = 1.0
    system_ir[300] = 0.3
    recorded_sweep = np.convolve(excitation, system_ir)
    recording = np.pad(recorded_sweep, (500, 1000))
    result = deconvolve_log_sweep(
        recording, excitation, sample_rate=sample_rate,
        start_hz=start_hz, end_hz=end_hz,
        sweep_start_sample=500,
        ir_pre_s=0.010, ir_post_s=0.050,
    )
    assert abs(result.detected_peak_sample - (result.expected_linear_peak_sample + 120)) < 0.001
    peak_index = round(result.detected_peak_sample - result.ir_start_sample)
    assert abs(result.impulse_response[peak_index] - 1.0) < 0.01
    reflection_index = peak_index + 180
    assert abs(result.impulse_response[reflection_index] / result.impulse_response[peak_index] - 0.3) < 0.02


def test_complex_frf_restores_absolute_delay_phase():
    sample_rate = 48_000
    duration = 1.5
    start_hz, end_hz = 30.0, 18_000.0
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=duration,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    ))
    sweep_n = round(duration * sample_rate)
    excitation = protocol.stereo[
        protocol.sweep_start_sample:protocol.sweep_start_sample + sweep_n, 0
    ]
    system_ir = np.zeros(512)
    system_ir[120] = 1.0
    system_ir[300] = 0.3
    recording = np.pad(np.convolve(excitation, system_ir), (500, 1000))
    deconvolution = deconvolve_log_sweep(
        recording, excitation, sample_rate=sample_rate,
        start_hz=start_hz, end_hz=end_hz, sweep_start_sample=500,
        ir_pre_s=0.075, ir_post_s=0.500,
    )
    frf = compute_complex_frf(
        deconvolution, sample_rate=sample_rate, fft_length=65_536, window_alpha=0.0
    )
    frequencies = frf.frequencies_hz
    expected = np.exp(-2j * np.pi * frequencies * 120 / sample_rate) * (
        1.0 + 0.3 * np.exp(-2j * np.pi * frequencies * 180 / sample_rate)
    )
    valid = (frequencies > 200) & (frequencies < 15_000)
    relative_error = np.abs(frf.transfer[valid] - expected[valid]) / np.maximum(
        np.abs(expected[valid]), 1e-12
    )
    assert frf.time_origin_samples == deconvolution.detected_peak_sample - deconvolution.expected_linear_peak_sample
    assert np.all(np.isfinite(frf.transfer[frf.valid_bins]))
    assert np.all(np.isnan(frf.transfer[~frf.valid_bins]))
    with pytest.raises(ValueError):
        compute_complex_frf(deconvolution, sample_rate=44_100)
    assert np.max(relative_error) < 0.02


def test_fractional_delay_is_preserved_in_complex_frf():
    sample_rate = 48_000
    start_hz, end_hz = 20.0, 20_000.0
    fractional_delay = 120.35
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=3.0,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    ))
    sweep_n = round(3.0 * sample_rate)
    excitation = protocol.stereo[
        protocol.sweep_start_sample:protocol.sweep_start_sample + sweep_n, 0
    ]
    tap_index = np.arange(512, dtype=np.float64)
    system_ir = np.sinc(tap_index - fractional_delay) * np.kaiser(512, 8.6)
    system_ir /= np.sum(system_ir)
    integer_start_recording = np.pad(np.convolve(excitation, system_ir), (500, 1000))
    start_offset = 0.375
    recording = _sample_fractional_positions(
        integer_start_recording,
        np.arange(len(integer_start_recording), dtype=np.float64) - start_offset,
    )
    deconvolution = deconvolve_log_sweep(
        recording, excitation, sample_rate=sample_rate,
        start_hz=start_hz, end_hz=end_hz, sweep_start_sample=500 + start_offset,
        ir_post_s=0.100,
    )
    measured_delay = deconvolution.detected_peak_sample - deconvolution.expected_linear_peak_sample
    assert abs(measured_delay - fractional_delay) < 0.001
    frf = compute_complex_frf(deconvolution, sample_rate=sample_rate, fft_length=32_768)
    frequencies = frf.frequencies_hz
    expected = np.exp(-2j * np.pi * frequencies * fractional_delay / sample_rate)
    valid = frf.valid_bins & (frequencies > 100) & (frequencies < 15_000)
    assert np.max(np.abs(frf.transfer[valid] - expected[valid])) < 1e-3


def test_full_band_sweep_frf_keeps_low_frequency_phase_stable():
    sample_rate = 48_000
    start_hz, end_hz = 20.0, 20_000.0
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=5.5,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    ))
    sweep_n = round(5.5 * sample_rate)
    excitation = protocol.stereo[
        protocol.sweep_start_sample:protocol.sweep_start_sample + sweep_n, 0
    ]
    system_ir = np.zeros(512)
    system_ir[120] = 1.0
    system_ir[300] = 0.3
    recording = np.pad(np.convolve(excitation, system_ir), (500, 1000))
    deconvolution = deconvolve_log_sweep(
        recording, excitation, sample_rate=sample_rate,
        start_hz=start_hz, end_hz=end_hz, sweep_start_sample=500,
    )
    frf = compute_complex_frf(deconvolution, sample_rate=sample_rate, fft_length=65_536)
    frequencies = frf.frequencies_hz
    expected = np.exp(-2j * np.pi * frequencies * 120 / sample_rate) * (
        1.0 + 0.3 * np.exp(-2j * np.pi * frequencies * 180 / sample_rate)
    )
    valid = frf.valid_bins & (frequencies >= 25) & (frequencies <= 100)
    relative_error = np.abs(frf.transfer[valid] - expected[valid]) / np.maximum(
        np.abs(expected[valid]), 1e-12
    )
    assert np.max(relative_error) < 0.02



def test_fractional_sweep_origin_preserves_fractional_multipath_phase():
    sample_rate = 48_000
    config = ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=1.5,
        sweep_start_hz=80.0, sweep_end_hz=18_000.0,
    )
    protocol = build_protocol(config)
    sweep_length = round(config.sweep_duration_s * sample_rate)
    excitation = protocol.stereo[
        protocol.sweep_start_sample:protocol.sweep_start_sample + sweep_length, 0
    ]
    taps = np.arange(1024, dtype=np.float64)

    def fractional_path(delay, amplitude=1.0):
        distance = taps - delay
        normalized = distance / 128.0
        inside = np.abs(normalized) < 1.0
        window = np.zeros_like(distance)
        window[inside] = (
            np.i0(8.6 * np.sqrt(1.0 - normalized[inside] ** 2)) / np.i0(8.6)
        )
        impulse = np.sinc(distance) * window
        impulse *= amplitude / np.sum(impulse)
        return impulse

    system_ir = (
        fractional_path(140.35, 1.0)
        + fractional_path(310.65, 0.3)
    )
    integer_origin_recording = np.pad(
        np.convolve(excitation, system_ir), (500, 1500)
    )
    fractional_origin = 500.375
    recording = _sample_fractional_positions(
        integer_origin_recording,
        np.arange(len(integer_origin_recording), dtype=np.float64) - 0.375,
    )
    frf = compute_complex_frf_from_sweep(
        recording,
        excitation,
        fractional_origin,
        sample_rate=sample_rate,
        pre_s=0.010,
        post_s=0.050,
        sweep_start_hz=config.sweep_start_hz,
        sweep_end_hz=config.sweep_end_hz,
        fft_length=131_072,
    )
    expected = np.fft.rfft(system_ir, n=131_072)
    valid = frf.valid_bins & (frf.frequencies_hz >= 500) & (frf.frequencies_hz <= 14_000)
    assert np.count_nonzero(valid) > 100
    assert np.max(np.abs(frf.transfer[valid] - expected[valid])) < 0.04


def test_end_to_end_capture_pipeline_preserves_reference_relative_delay():
    sample_rate = 48_000
    config = ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=1.0,
        sweep_start_hz=100.0, sweep_end_hz=18_000.0, marker_gap_s=0.1,
    )
    protocol = build_protocol(config)
    reference_ir = np.zeros(180)
    reference_ir[100] = 0.8
    target_ir = np.zeros(512)
    target_ir[240] = 1.0
    target_ir[420] = 0.25
    reference_path = np.convolve(protocol.stereo[:, 1], reference_ir)
    target_path = np.convolve(protocol.stereo[:, 0], target_ir)
    playback_capture = np.zeros(max(len(reference_path), len(target_path)))
    playback_capture[:len(reference_path)] += reference_path
    playback_capture[:len(target_path)] += target_path
    playback_capture = np.pad(playback_capture, (0, 1000))
    ratio = 1.0004
    capture_positions = np.arange(int((len(playback_capture) - 1) * ratio) + 1) / ratio
    raw = _sample_fractional_positions(playback_capture, capture_positions)
    raw = np.pad(raw, (250, 0))
    result = analyze_capture(
        raw, protocol, ir_pre_s=0.010, ir_post_s=0.050,
        fft_length=131_072,
    )
    assert result.quality_report.accepted
    assert abs(result.clock_estimate.drift_ppm - 400) < 2, (
        f"drift={result.clock_estimate.drift_ppm:.3f} ppm; "
        f"marker1={result.clock_estimate.marker_1.sample_position:.4f}; "
        f"marker2={result.clock_estimate.marker_2.sample_position:.4f}; "
        f"expected separation={protocol.marker_separation_samples}"
    )
    assert result.corrected_recording is not None
    assert result.deconvolution is not None
    assert result.frf is not None
    assert result.broadband_snr_report is not None
    assert result.broadband_snr_report.accepted
    assert result.ir_tail_report is not None
    assert 0.0 <= result.ir_tail_report.tail_energy_fraction <= 1.0
    assert result.frequency_snr_report is not None
    assert result.frequency_snr_report.accepted
    assert result.capture_quality_ready
    assert result.recommendation_ready  # compatibility alias; series gate is separate
    measured_relative_delay = (
        result.deconvolution.detected_peak_sample
        - result.deconvolution.expected_linear_peak_sample
    )
    assert abs(measured_relative_delay - 140) < 0.05
    frequencies = result.frf.frequencies_hz
    expected = np.exp(-2j * np.pi * frequencies * 140 / sample_rate) * (
        1.0 + 0.25 * np.exp(-2j * np.pi * frequencies * 180 / sample_rate)
    )
    valid = result.frf.valid_bins & (frequencies > 300) & (frequencies < 14_000)
    assert np.max(np.abs(result.frf.transfer[valid] - expected[valid])) < 0.04


def test_capture_pipeline_blocks_recommendation_when_broadband_snr_is_low():
    sample_rate = 48_000
    config = ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=1.0,
        sweep_start_hz=100.0, sweep_end_hz=18_000.0, marker_gap_s=0.1,
    )
    protocol = build_protocol(config)
    reference_ir = np.zeros(180)
    reference_ir[100] = 0.8
    weak_target_ir = np.zeros(512)
    weak_target_ir[240] = 0.01
    reference_path = np.convolve(protocol.stereo[:, 1], reference_ir)
    target_path = np.convolve(protocol.stereo[:, 0], weak_target_ir)
    playback_capture = np.zeros(max(len(reference_path), len(target_path)))
    playback_capture[:len(reference_path)] += reference_path
    playback_capture[:len(target_path)] += target_path
    playback_capture = np.pad(playback_capture, (0, 1000))
    raw = playback_capture.copy()
    raw += np.random.default_rng(2026).normal(0.0, 0.005, len(raw))
    raw = np.pad(raw, (250, 0))
    result = analyze_capture(
        raw, protocol, ir_pre_s=0.010, ir_post_s=0.050,
        fft_length=131_072, min_broadband_snr_db=20.0,
    )
    assert result.quality_report.accepted
    assert result.broadband_snr_report is not None
    assert not result.broadband_snr_report.accepted
    assert not result.recommendation_ready


def test_low_snr_out_of_band_bins_are_masked_without_rejecting_usable_capture():
    sample_rate = 48_000
    config = ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=1.0,
        sweep_start_hz=100.0, sweep_end_hz=18_000.0, marker_gap_s=0.1,
    )
    protocol = build_protocol(config)
    reference_ir = np.zeros(180)
    reference_ir[100] = 0.8
    # A 64-sample moving average gives the target a real low-pass acoustic
    # envelope. Its high-frequency FRF bins should be excluded when buried
    # below the measured noise, while the usable lower bands remain available.
    target_ir = np.ones(64, dtype=np.float64) / 64.0
    reference_path = np.convolve(protocol.stereo[:, 1], reference_ir)
    target_path = np.convolve(protocol.stereo[:, 0], target_ir)
    playback_capture = np.zeros(max(len(reference_path), len(target_path)))
    playback_capture[:len(reference_path)] += reference_path
    playback_capture[:len(target_path)] += target_path
    playback_capture = np.pad(playback_capture, (0, 1_000))
    raw = playback_capture + np.random.default_rng(20261206).normal(
        0.0, 2e-5, len(playback_capture)
    )
    raw = np.pad(raw, (250, 0))

    result = analyze_capture(
        raw, protocol, ir_pre_s=0.010, ir_post_s=0.050,
        fft_length=131_072,
    )

    assert result.frequency_snr_report is not None
    assert not result.frequency_snr_report.accepted
    assert any(band.accepted for band in result.frequency_snr_report.bands)
    assert any(not band.accepted for band in result.frequency_snr_report.bands)
    assert result.frf is not None
    assert result.capture_quality_ready
    for band in result.frequency_snr_report.bands:
        band_bins = (
            (result.frf.frequencies_hz >= band.low_hz)
            & (result.frf.frequencies_hz < band.high_hz)
        )
        if not band.accepted:
            assert not np.any(result.frf.valid_bins & band_bins)
        else:
            assert np.count_nonzero(result.frf.valid_bins & band_bins) >= 3


def test_quality_gate_rejects_clipping_and_excess_drift():
    clock = estimate_clock_drift((
        type("M", (), {"sample_position": 0.0, "normalized_peak": 0.9})(),
        type("M", (), {"sample_position": 10020.0, "normalized_peak": 0.8})(),
    ), 10000)
    report = assess_capture_quality(np.r_[np.zeros(100), 1.0], clock, max_abs_drift_ppm=100)
    assert not report.accepted
    assert "microphone recording is clipped" in report.reasons
    assert "playback/recording clock drift exceeds configured limit" in report.reasons


def test_workflow_requires_manual_confirmation_and_never_auto_applies_dsp():
    w = MeasurementWorkflow("right_cdt")
    with pytest.raises(RuntimeError):
        w.confirm_routing()
    w.routing_prepared()
    assert w.state is MeasurementState.WAIT_ROUTING_CONFIRMATION
    w.confirm_routing()
    w.level_calibration_finished(True)
    w.capture_finished()
    w.quality_result(True)
    w.analysis_finished(True)
    assert w.state is MeasurementState.REPEAT_MEASUREMENT
    for _ in range(2):
        w.start_repeat_measurement()
        w.capture_finished()
        w.quality_result(True)
        w.analysis_finished(True)
    assert w.completed_repeats == 3
    assert w.state is MeasurementState.REPEATABILITY_CHECK
    w.repeatability_result(True)
    w.recommendation_presented()
    assert w.state is MeasurementState.WAIT_MANUAL_DSP_EDIT
    w.confirm_manual_dsp_edit()
    assert w.state is MeasurementState.VERIFY_MEASUREMENT
    w.verification_result(True)
    assert w.state is MeasurementState.COMPLETE


def test_workflow_retry_requires_new_manual_routing_confirmation():
    w = MeasurementWorkflow("left_midbass")
    w.routing_prepared()
    w.confirm_routing()
    w.level_calibration_finished(True)
    w.capture_finished()
    w.quality_result(False)
    assert w.state is MeasurementState.RETRY
    w.restart_after_retry()
    assert w.state is MeasurementState.PREPARE_ROUTING
    assert not w.routing_confirmed
    assert w.completed_repeats == 0


def test_workflow_repeatability_failure_blocks_recommendation():
    w = MeasurementWorkflow("left_midbass", required_repeats=2)
    w.routing_prepared()
    w.confirm_routing()
    w.level_calibration_finished(True)
    w.capture_finished()
    w.quality_result(True)
    w.analysis_finished(True)
    w.start_repeat_measurement()
    w.capture_finished()
    w.quality_result(True)
    w.analysis_finished(True)
    assert w.state is MeasurementState.REPEATABILITY_CHECK
    w.repeatability_result(False)
    assert w.state is MeasurementState.RETRY
    with pytest.raises(RuntimeError):
        w.recommendation_presented()


def test_workflow_requires_at_least_two_repeats():
    with pytest.raises(ValueError):
        MeasurementWorkflow("speaker", required_repeats=1)


def test_end_to_end_measurement_accepts_target_arriving_before_reference():
    """A target driver may acoustically arrive earlier than the right-CDT marker.

    The reference marker path is delayed by 55 ms while the target sweep path
    is delayed by 10 ms. The resulting -45 ms relative arrival must not be
    clipped by an arbitrary 10 ms pre-search window.
    """
    sample_rate = 48_000
    ratio = 1.00025
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate,
        sweep_duration_s=1.5,
        marker_gap_s=0.1,
        sweep_start_hz=30.0,
        sweep_end_hz=18_000.0,
    ))
    reference_ir = np.zeros(4096)
    reference_ir[round(0.055 * sample_rate)] = 1.0
    target_ir = np.zeros(4096)
    target_ir[round(0.010 * sample_rate)] = 1.0
    recorded = (
        np.convolve(protocol.stereo[:, 1], reference_ir)
        + np.convolve(protocol.stereo[:, 0], target_ir)
    )
    recorded = np.pad(recorded, (317, 2000))
    capture_positions = np.arange(int(len(recorded) * ratio), dtype=np.float64) / ratio
    padded_recording = np.pad(recorded, (32, 32))
    capture = _sample_fractional_positions(padded_recording, capture_positions + 32)
    result = analyze_capture(capture, protocol)
    assert result.quality_report.accepted
    assert abs(result.clock_estimate.drift_ppm - 250.0) < 3.0
    assert result.frf is not None
    measured_relative_delay = (
        result.deconvolution.detected_peak_sample
        - result.deconvolution.expected_linear_peak_sample
    ) / sample_rate
    expected_relative_delay = 0.010 - 0.055
    assert abs(measured_relative_delay - expected_relative_delay) < 2.0 / sample_rate
    frequencies = result.frf.frequencies_hz
    expected_frf = np.exp(-2j * np.pi * frequencies * expected_relative_delay)
    valid = result.frf.valid_bins & (frequencies >= 100) & (frequencies <= 15_000)
    phase_transfer_error = np.abs(result.frf.transfer[valid] - expected_frf[valid])
    assert np.percentile(phase_transfer_error, 95) < 0.01, (
        float(result.clock_estimate.drift_ppm),
        float(np.percentile(phase_transfer_error, 95)),
        float(frequencies[valid][int(np.argmax(phase_transfer_error))]),
    )


def test_complex_frf_survives_stronger_late_reflection_than_direct_path():
    """A later, stronger reflection may be the extraction anchor; phase must remain absolute."""
    sample_rate = 48_000
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate,
        sweep_duration_s=1.5,
        marker_gap_s=0.1,
        sweep_start_hz=30.0,
        sweep_end_hz=18_000.0,
    ))
    reference_ir = np.zeros(4096)
    reference_ir[round(0.055 * sample_rate)] = 1.0
    target_ir = np.zeros(4096)
    target_ir[round(0.010 * sample_rate)] = 0.4
    target_ir[round(0.013 * sample_rate)] = 1.0
    recorded = (
        np.convolve(protocol.stereo[:, 1], reference_ir)
        + np.convolve(protocol.stereo[:, 0], target_ir)
    )
    recorded = np.pad(recorded, (211, 2000))
    result = analyze_capture(recorded, protocol)
    assert result.frf is not None
    frequencies = result.frf.frequencies_hz
    # FRF time origin is the acoustic right-CDT marker (55 ms), not
    # the electrical playback start.
    expected = (
        0.4 * np.exp(-2j * np.pi * frequencies * (0.010 - 0.055))
        + np.exp(-2j * np.pi * frequencies * (0.013 - 0.055))
    )
    valid = result.frf.valid_bins & (frequencies >= 100) & (frequencies <= 15_000)
    useful = valid & (np.abs(expected) > 0.1)
    relative_error = np.abs(result.frf.transfer[useful] - expected[useful]) / np.abs(expected[useful])
    worst = int(np.argmax(relative_error))
    useful_frequencies = frequencies[useful]
    assert np.max(relative_error) < 0.03, (
        float(useful_frequencies[worst]),
        float(relative_error[worst]),
        float(result.deconvolution.detected_peak_sample - result.deconvolution.expected_linear_peak_sample),
        complex(result.frf.transfer[useful][worst]),
        complex(expected[useful][worst]),
    )



def test_complex_frf_window_length_exposes_truncated_multipath_tail():
    """A short post-window truncates late reflections and biases the complex FRF."""
    sample_rate = 48_000
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate,
        sweep_duration_s=1.5,
        marker_gap_s=0.1,
        marker_post_gap_s=0.75,
        sweep_start_hz=30.0,
        sweep_end_hz=18_000.0,
    ))
    direct_delay = round(0.008 * sample_rate)
    reflection_delay = round(0.028 * sample_rate)
    target_ir = np.zeros(reflection_delay + 1)
    target_ir[direct_delay] = 1.0
    target_ir[reflection_delay] = 0.55
    response = np.convolve(protocol.stereo[:, 0], target_ir)
    response = np.pad(response, (300, 2048))
    excitation = protocol.stereo[
        protocol.sweep_start_sample:
        protocol.sweep_start_sample + protocol.sweep_length_samples, 0
    ]
    sweep_start = protocol.sweep_start_sample + 300

    long_window = compute_complex_frf_from_sweep(
        response, excitation, sweep_start,
        sample_rate=sample_rate, pre_s=0.075, post_s=0.050,
        sweep_start_hz=30.0, sweep_end_hz=18_000.0,
        fft_length=131_072,
    )
    short_window = compute_complex_frf_from_sweep(
        response, excitation, sweep_start,
        sample_rate=sample_rate, pre_s=0.075, post_s=0.010,
        sweep_start_hz=30.0, sweep_end_hz=18_000.0,
        fft_length=131_072,
    )
    frequencies = long_window.frequencies_hz
    expected = (
        np.exp(-2j * np.pi * frequencies * (direct_delay / sample_rate))
        + 0.55 * np.exp(-2j * np.pi * frequencies * (reflection_delay / sample_rate))
    )
    valid = (
        long_window.valid_bins & short_window.valid_bins
        & (frequencies >= 100.0) & (frequencies <= 15_000.0)
        & (np.abs(expected) > 0.15)
    )
    long_error = (
        np.abs(long_window.transfer[valid] - expected[valid])
        / np.abs(expected[valid])
    )
    short_error = (
        np.abs(short_window.transfer[valid] - expected[valid])
        / np.abs(expected[valid])
    )
    assert np.percentile(long_error, 95) < 0.02
    assert np.percentile(short_error, 95) > np.percentile(long_error, 95) * 2.0


def test_full_sweep_frf_preserves_long_decaying_multipath_tail_inside_post_window():
    sample_rate = 48_000
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate,
        sweep_duration_s=1.5,
        marker_gap_s=0.1,
        marker_post_gap_s=0.75,
        sweep_start_hz=30.0,
        sweep_end_hz=18_000.0,
    ))
    rng = np.random.default_rng(20261205)
    direct_delay = round(0.008 * sample_rate)
    tail_length = round(0.450 * sample_rate)
    impulse = np.zeros(direct_delay + tail_length + 1, dtype=np.float64)
    impulse[direct_delay] = 1.0
    tail_time = np.arange(tail_length + 1) / sample_rate
    tail = rng.normal(0.0, 1.0, tail_length + 1)
    tail *= 0.025 * np.exp(-tail_time / 0.12)
    tail[-round(0.020 * sample_rate):] *= np.linspace(
        1.0, 0.0, round(0.020 * sample_rate)
    )
    impulse[direct_delay:] += tail

    response = np.convolve(protocol.stereo[:, 0], impulse)
    response = np.pad(response, (300, 2048))
    excitation = protocol.stereo[
        protocol.sweep_start_sample:
        protocol.sweep_start_sample + protocol.sweep_length_samples, 0
    ]
    sweep_start = protocol.sweep_start_sample + 300
    measured = compute_complex_frf_from_sweep(
        response, excitation, sweep_start,
        sample_rate=sample_rate, pre_s=0.075, post_s=0.500,
        sweep_start_hz=30.0, sweep_end_hz=18_000.0,
        fft_length=131_072,
    )
    expected = np.fft.rfft(impulse, n=131_072)
    frequencies = measured.frequencies_hz
    valid = (
        measured.valid_bins
        & (frequencies >= 100.0)
        & (frequencies <= 15_000.0)
        & (np.abs(expected) > 0.15)
    )
    relative_error = (
        np.abs(measured.transfer[valid] - expected[valid])
        / np.abs(expected[valid])
    )
    assert np.count_nonzero(valid) > 1000
    assert np.percentile(relative_error, 95) < 0.02


def test_extending_frf_post_window_reduces_bias_when_response_tail_exceeds_500ms():
    sample_rate = 48_000
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate,
        sweep_duration_s=1.5,
        marker_gap_s=0.1,
        marker_post_gap_s=0.75,
        sweep_start_hz=30.0,
        sweep_end_hz=18_000.0,
    ))
    rng = np.random.default_rng(650500)
    direct_delay = round(0.008 * sample_rate)
    tail_length = round(0.650 * sample_rate)
    impulse = np.zeros(direct_delay + tail_length + 1, dtype=np.float64)
    impulse[direct_delay] = 1.0
    tail_time = np.arange(tail_length + 1) / sample_rate
    tail = rng.normal(0.0, 1.0, tail_length + 1)
    tail *= 0.08 * np.exp(-tail_time / 0.28)
    impulse[direct_delay:] += tail

    response = np.convolve(protocol.stereo[:, 0], impulse)
    response = np.pad(response, (300, 2048))
    excitation = protocol.stereo[
        protocol.sweep_start_sample:
        protocol.sweep_start_sample + protocol.sweep_length_samples, 0
    ]
    sweep_start = protocol.sweep_start_sample + 300
    short = compute_complex_frf_from_sweep(
        response, excitation, sweep_start,
        sample_rate=sample_rate, pre_s=0.075, post_s=0.500,
        sweep_start_hz=30.0, sweep_end_hz=18_000.0,
        fft_length=131_072,
    )
    extended = compute_complex_frf_from_sweep(
        response, excitation, sweep_start,
        sample_rate=sample_rate, pre_s=0.075, post_s=0.700,
        sweep_start_hz=30.0, sweep_end_hz=18_000.0,
        fft_length=131_072,
    )
    expected = np.fft.rfft(impulse, n=131_072)
    frequencies = short.frequencies_hz
    valid = (
        short.valid_bins & extended.valid_bins
        & (frequencies >= 100.0) & (frequencies <= 15_000.0)
        & (np.abs(expected) > 0.15)
    )
    short_error = np.abs(short.transfer[valid] - expected[valid]) / np.abs(expected[valid])
    extended_error = (
        np.abs(extended.transfer[valid] - expected[valid]) / np.abs(expected[valid])
    )
    short_phase_error = np.abs(np.rad2deg(np.angle(
        short.transfer[valid] / expected[valid]
    )))
    extended_phase_error = np.abs(np.rad2deg(np.angle(
        extended.transfer[valid] / expected[valid]
    )))
    assert np.percentile(short_error, 95) > 0.02
    assert np.percentile(extended_error, 95) < np.percentile(short_error, 95) * 0.5
    # A truncated decaying tail must also be visible as phase bias, not merely
    # as a magnitude error hidden by a broad complex-error metric.
    assert np.percentile(short_phase_error, 95) > 0.1
    assert (
        np.percentile(extended_phase_error, 95)
        < np.percentile(short_phase_error, 95) * 0.5
    )



def test_primary_full_sweep_frf_is_contaminated_by_memoryless_cubic_distortion():
    """Y/X is not a linear FRF estimator when the emitter is nonlinear."""
    sample_rate = 48_000
    measured = []
    linear_frf = None

    for sweep_level in (0.06, 0.12):
        protocol = build_protocol(ProtocolConfig(
            sample_rate=sample_rate, sweep_duration_s=1.5,
            sweep_start_hz=30.0, sweep_end_hz=18_000.0,
            sweep_level=sweep_level,
        ))
        start = protocol.sweep_start_sample
        stop = start + protocol.sweep_length_samples
        excitation = protocol.stereo[start:stop, 0]
        linear_recording = np.zeros(protocol.stereo.shape[0], dtype=np.float64)
        linear_recording[start:stop] = excitation

        # A bounded memoryless cubic term models a simple odd-order
        # nonlinearity. Peak output remains well below digital clipping.
        nonlinear_recording = linear_recording + 20.0 * linear_recording ** 3
        assert np.max(np.abs(nonlinear_recording)) < 0.20
        if sweep_level == 0.12:
            linear_frf = compute_complex_frf_from_sweep(
                linear_recording, excitation, float(start),
                sample_rate=sample_rate, pre_s=0.075, post_s=0.500,
                sweep_start_hz=30.0, sweep_end_hz=18_000.0,
                fft_length=131_072,
            )
        measured.append(compute_complex_frf_from_sweep(
            nonlinear_recording, excitation, float(start),
            sample_rate=sample_rate, pre_s=0.075, post_s=0.500,
            sweep_start_hz=30.0, sweep_end_hz=18_000.0,
            fft_length=131_072,
        ))

    assert linear_frf is not None
    band = (
        (linear_frf.frequencies_hz >= 200.0)
        & (linear_frf.frequencies_hz <= 10_000.0)
        & linear_frf.valid_bins & measured[0].valid_bins & measured[1].valid_bins
    )
    linear_error_db = np.abs(linear_frf.magnitude_db[band])
    ripple_db = [
        np.percentile(response.magnitude_db[band], 95)
        - np.percentile(response.magnitude_db[band], 5)
        for response in measured
    ]
    assert np.max(linear_error_db) < 1e-8
    assert ripple_db[1] > 1.0
    assert ripple_db[1] > ripple_db[0] + 0.5



def test_ess_deconvolution_places_cubic_third_harmonic_before_linear_peak():
    sample_rate = 48_000
    start_hz, end_hz, duration = 100.0, 8_000.0, 1.5
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=duration,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    ))
    start = protocol.sweep_start_sample
    excitation = protocol.stereo[
        start:start + protocol.sweep_length_samples, 0
    ]
    recording = np.zeros(protocol.stereo.shape[0], dtype=np.float64)
    recording[start:start + len(excitation)] = (
        excitation + 20.0 * excitation ** 3
    )
    deconvolution = deconvolve_log_sweep(
        recording, excitation, sample_rate=sample_rate,
        start_hz=start_hz, end_hz=end_hz,
        sweep_start_sample=float(start), ir_pre_s=0.075, ir_post_s=0.500,
    )
    full_ir = _fft_full_convolution(recording, deconvolution.inverse_filter)
    harmonic_offset = (
        duration * np.log(3.0) / np.log(end_hz / start_hz) * sample_rate
    )
    harmonic_center = int(round(
        deconvolution.detected_peak_sample - harmonic_offset
    ))
    radius = round(0.004 * sample_rate)
    third_harmonic_peak = float(np.max(np.abs(
        full_ir[harmonic_center - radius:harmonic_center + radius + 1]
    )))
    relative_h3_db = 20.0 * np.log10(
        max(third_harmonic_peak, 1e-15) / abs(deconvolution.peak_value)
    )
    assert -36.0 < relative_h3_db < -18.0



def test_ess_deconvolution_places_quadratic_second_harmonic_before_linear_peak():
    sample_rate = 48_000
    start_hz, end_hz, duration = 100.0, 8_000.0, 1.5
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=duration,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    ))
    start = protocol.sweep_start_sample
    excitation = protocol.stereo[
        start:start + protocol.sweep_length_samples, 0
    ]
    recording = np.zeros(protocol.stereo.shape[0], dtype=np.float64)
    recording[start:start + len(excitation)] = (
        excitation + excitation ** 2
    )
    deconvolution = deconvolve_log_sweep(
        recording, excitation, sample_rate=sample_rate,
        start_hz=start_hz, end_hz=end_hz,
        sweep_start_sample=float(start), ir_pre_s=0.075, ir_post_s=0.500,
    )
    full_ir = _fft_full_convolution(recording, deconvolution.inverse_filter)
    harmonic_offset = (
        duration * np.log(2.0) / np.log(end_hz / start_hz) * sample_rate
    )
    harmonic_center = int(round(
        deconvolution.detected_peak_sample - harmonic_offset
    ))
    radius = round(0.004 * sample_rate)
    second_harmonic_peak = float(np.max(np.abs(
        full_ir[harmonic_center - radius:harmonic_center + radius + 1]
    )))
    relative_h2_db = 20.0 * np.log10(
        max(second_harmonic_peak, 1e-15) / abs(deconvolution.peak_value)
    )
    assert -30.0 < relative_h2_db < -18.0



def test_ess_harmonic_report_can_flag_early_linear_arrival_as_harmonic_energy():
    sample_rate = 48_000
    start_hz, end_hz = 100.0, 8_000.0
    sweep_duration = 3.0
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=sweep_duration,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    ))
    start = protocol.sweep_start_sample
    excitation = protocol.stereo[
        start:start + protocol.sweep_length_samples, 0
    ]
    offset_s = (
        sweep_duration * np.log(2.0) / np.log(end_hz / start_hz)
    )
    # Two strictly linear acoustic paths: a weaker early arrival and a
    # stronger delayed reflection. The early arrival lands in the H2 window
    # relative to the strongest (late) impulse, despite zero nonlinearity.
    early_delay_s = 0.80
    late_delay_s = early_delay_s + offset_s
    impulse_response = np.zeros(round((late_delay_s + 0.02) * sample_rate))
    impulse_response[round(early_delay_s * sample_rate)] = 0.2
    impulse_response[round(late_delay_s * sample_rate)] = 1.0
    linear_output = np.convolve(excitation, impulse_response)
    recording = np.zeros(
        protocol.stereo.shape[0] + len(impulse_response), dtype=np.float64
    )
    recording[start:start + len(linear_output)] = linear_output
    deconvolution = deconvolve_log_sweep(
        recording, excitation, sample_rate=sample_rate,
        start_hz=start_hz, end_hz=end_hz,
        sweep_start_sample=float(start), ir_pre_s=0.075, ir_post_s=1.5,
    )
    report = assess_ess_harmonic_levels(
        recording, protocol, float(start), deconvolution,
        max_order=2, window_s=0.008,
    )
    h2 = next(item for item in report.harmonics if item.order == 2)
    assert report.diagnostic_only
    # This is deliberately not treated as a distortion pass/fail threshold:
    # a linear multipath response can produce a large pre-peak window level.
    assert h2.peak_level_db > -25.0


def test_ess_harmonic_report_remains_diagnostic_with_long_linear_multipath_tail():
    sample_rate = 48_000
    start_hz, end_hz = 100.0, 8_000.0
    sweep_duration = 3.0
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=sweep_duration,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    ))
    start = protocol.sweep_start_sample
    excitation = protocol.stereo[
        start:start + protocol.sweep_length_samples, 0
    ]
    offset_s = sweep_duration * np.log(2.0) / np.log(end_hz / start_hz)
    early_delay = round(0.65 * sample_rate)
    late_delay = early_delay + round(offset_s * sample_rate)
    tail_length = round(0.80 * sample_rate)
    rng = np.random.default_rng(20261206)
    impulse = np.zeros(late_delay + tail_length + 1, dtype=np.float64)
    impulse[early_delay] = 0.18
    tail = rng.normal(0.0, 1.0, tail_length + 1)
    tail_time = np.arange(tail_length + 1) / sample_rate
    tail *= 0.025 * np.exp(-tail_time / 0.22)
    impulse[early_delay:early_delay + tail_length + 1] += tail
    impulse[late_delay] += 1.0
    linear_output = np.convolve(excitation, impulse)
    recording = np.zeros(
        protocol.stereo.shape[0] + len(impulse), dtype=np.float64
    )
    recording[start:start + len(linear_output)] = linear_output
    deconvolution = deconvolve_log_sweep(
        recording, excitation, sample_rate=sample_rate,
        start_hz=start_hz, end_hz=end_hz,
        sweep_start_sample=float(start), ir_pre_s=0.075, ir_post_s=1.5,
    )
    report = assess_ess_harmonic_levels(
        recording, protocol, float(start), deconvolution,
        max_order=2, window_s=0.008,
    )
    h2 = next(item for item in report.harmonics if item.order == 2)
    assert report.diagnostic_only
    # This is a linear system. The long tail and early paths can occupy the
    # nominal H2 window; a high report value must not be interpreted as THD.
    assert np.isfinite(h2.peak_level_db)
    assert h2.peak_level_db > -35.0


def test_ess_harmonic_report_is_sensitive_to_added_capture_noise_but_not_a_gate():
    sample_rate = 48_000
    start_hz, end_hz = 100.0, 8_000.0
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=2.5,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    ))
    start = protocol.sweep_start_sample
    excitation = protocol.stereo[
        start:start + protocol.sweep_length_samples, 0
    ]
    clean = np.zeros(protocol.stereo.shape[0], dtype=np.float64)
    clean[start:start + len(excitation)] = excitation
    rng = np.random.default_rng(20261207)
    noisy = clean + rng.normal(0.0, 0.01, clean.size)

    def report_h2(recording):
        deconvolution = deconvolve_log_sweep(
            recording, excitation, sample_rate=sample_rate,
            start_hz=start_hz, end_hz=end_hz,
            sweep_start_sample=float(start), ir_pre_s=0.075, ir_post_s=0.500,
        )
        report = assess_ess_harmonic_levels(
            recording, protocol, float(start), deconvolution,
            max_order=2, window_s=0.008,
        )
        return report, next(item for item in report.harmonics if item.order == 2)

    clean_report, clean_h2 = report_h2(clean)
    noisy_report, noisy_h2 = report_h2(noisy)
    assert clean_report.diagnostic_only and noisy_report.diagnostic_only
    assert np.isfinite(clean_h2.peak_level_db)
    assert np.isfinite(noisy_h2.peak_level_db)
    # Noise may raise the apparent pre-peak energy. No universal rejection
    # threshold is inferred from this deliberately synthetic noise level.
    assert noisy_h2.peak_level_db > clean_h2.peak_level_db + 3.0


def test_ess_harmonic_offsets_and_usable_bands_follow_sweep_duration_and_band():
    sample_rate = 48_000
    cases = (
        (100.0, 8_000.0, 2.5),
        (100.0, 12_000.0, 3.5),
        (200.0, 12_000.0, 4.0),
    )
    for start_hz, end_hz, duration_s in cases:
        protocol = build_protocol(ProtocolConfig(
            sample_rate=sample_rate, sweep_duration_s=duration_s,
            sweep_start_hz=start_hz, sweep_end_hz=end_hz,
        ))
        start = protocol.sweep_start_sample
        excitation = protocol.stereo[
            start:start + protocol.sweep_length_samples, 0
        ]
        recording = np.zeros(protocol.stereo.shape[0], dtype=np.float64)
        recording[start:start + len(excitation)] = 0.61 * excitation
        deconvolution = deconvolve_log_sweep(
            recording, excitation, sample_rate=sample_rate,
            start_hz=start_hz, end_hz=end_hz,
            sweep_start_sample=float(start), ir_pre_s=0.075, ir_post_s=0.500,
        )
        report = assess_ess_harmonic_levels(
            recording, protocol, float(start), deconvolution,
            max_order=4, window_s=0.008,
        )
        by_order = {item.order: item for item in report.harmonics}
        sweep_duration = protocol.sweep_length_samples / sample_rate
        log_ratio = np.log(end_hz / start_hz)
        for order, item in by_order.items():
            expected_offset = sweep_duration * np.log(order) / log_ratio
            expected_fmax = min(end_hz, sample_rate / (2.0 * order))
            expected_fraction = np.log(expected_fmax / start_hz) / log_ratio
            assert np.isclose(item.time_offset_s, expected_offset, atol=1e-12)
            assert np.isclose(item.usable_fmax_hz, expected_fmax, atol=1e-12)
            assert np.isclose(item.usable_sweep_fraction, expected_fraction, atol=1e-12)
        # A longer sweep increases absolute harmonic separation, while the
        # usable fundamental band is governed by Nyquist/order, not duration.
        assert 2 in by_order
        assert by_order[2].time_offset_s > 0.0


def test_ess_harmonic_orders_without_nonaliased_fundamental_band_are_omitted():
    sample_rate = 48_000
    start_hz, end_hz = 5_000.0, 10_000.0
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=4.0,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    ))
    start = protocol.sweep_start_sample
    excitation = protocol.stereo[
        start:start + protocol.sweep_length_samples, 0
    ]
    recording = np.zeros(protocol.stereo.shape[0], dtype=np.float64)
    recording[start:start + len(excitation)] = 0.61 * excitation
    deconvolution = deconvolve_log_sweep(
        recording, excitation, sample_rate=sample_rate,
        start_hz=start_hz, end_hz=end_hz,
        sweep_start_sample=float(start), ir_pre_s=0.075, ir_post_s=0.500,
    )
    report = assess_ess_harmonic_levels(
        recording, protocol, float(start), deconvolution,
        max_order=5, window_s=0.008,
    )
    assert all(item.order < 5 for item in report.harmonics)
    assert any("order 5: no non-aliased fundamental sweep band" in reason
               for reason in report.reasons)


def test_ess_harmonic_report_matches_finite_inverse_sweep_sidelobes_for_direct_path():
    sample_rate = 48_000
    start_hz, end_hz = 100.0, 8_000.0
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=2.5,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    ))
    start = protocol.sweep_start_sample
    excitation = protocol.stereo[
        start:start + protocol.sweep_length_samples, 0
    ]
    recording = np.zeros(protocol.stereo.shape[0], dtype=np.float64)
    recording[start:start + len(excitation)] = 0.73 * excitation
    deconvolution = deconvolve_log_sweep(
        recording, excitation, sample_rate=sample_rate,
        start_hz=start_hz, end_hz=end_hz,
        sweep_start_sample=float(start), ir_pre_s=0.075, ir_post_s=0.500,
    )
    report = assess_ess_harmonic_levels(
        recording, protocol, float(start), deconvolution,
        max_order=2, window_s=0.008,
    )
    h2 = next(item for item in report.harmonics if item.order == 2)

    # In a linear direct path, pre-peak H2-window energy is the finite
    # autocorrelation sidelobe of the exact excitation/inverse-filter pair.
    reference = 0.73 * _fft_full_convolution(
        excitation, deconvolution.inverse_filter
    )
    offset_s = (
        protocol.sweep_length_samples / sample_rate
        * np.log(2.0) / np.log(end_hz / start_hz)
    )
    center = deconvolution.detected_peak_sample - offset_s * sample_rate
    half_window = round(0.008 * sample_rate / 2.0)
    begin = int(np.floor(center)) - half_window - start
    end = int(np.floor(center)) + half_window + 1 - start
    expected_peak = np.max(np.abs(reference[begin:end]))
    expected_ratio = expected_peak / abs(deconvolution.peak_value)
    expected_db = 20.0 * np.log10(expected_ratio)
    assert np.isclose(h2.peak_level_db, expected_db, atol=1e-8)


def test_ess_harmonic_ratio_is_level_invariant_for_a_linear_direct_path():
    sample_rate = 48_000
    start_hz, end_hz = 100.0, 8_000.0
    levels = (0.035, 0.07)
    h2_levels = []
    for sweep_level in levels:
        protocol = build_protocol(ProtocolConfig(
            sample_rate=sample_rate, sweep_duration_s=2.5,
            sweep_start_hz=start_hz, sweep_end_hz=end_hz,
            sweep_level=sweep_level,
        ))
        start = protocol.sweep_start_sample
        excitation = protocol.stereo[
            start:start + protocol.sweep_length_samples, 0
        ]
        # A purely linear direct path: changing playback level must scale
        # the harmonic-window energy and linear peak equally.
        recording = np.zeros(protocol.stereo.shape[0], dtype=np.float64)
        recording[start:start + len(excitation)] = 0.73 * excitation
        deconvolution = deconvolve_log_sweep(
            recording, excitation, sample_rate=sample_rate,
            start_hz=start_hz, end_hz=end_hz,
            sweep_start_sample=float(start), ir_pre_s=0.075, ir_post_s=0.500,
        )
        report = assess_ess_harmonic_levels(
            recording, protocol, float(start), deconvolution,
            max_order=2, window_s=0.008,
        )
        h2 = next(item for item in report.harmonics if item.order == 2)
        assert np.isfinite(h2.peak_level_db)
        h2_levels.append(h2.peak_level_db)
    # This checks normalization consistency only; it does not prove that the
    # residual pre-peak energy is distortion or that it is negligible.
    assert abs(h2_levels[1] - h2_levels[0]) < 0.02


def test_ess_harmonic_report_is_stable_when_separated_reference_markers_share_mono_capture():
    sample_rate = 48_000
    start_hz, end_hz = 100.0, 8_000.0
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=2.5,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    ))
    start = protocol.sweep_start_sample
    sweep = protocol.stereo[:, 0].copy()
    marker = protocol.stereo[:, 1].copy()

    def h2_level(recording):
        excitation = sweep[start:start + protocol.sweep_length_samples]
        deconvolution = deconvolve_log_sweep(
            recording, excitation, sample_rate=sample_rate,
            start_hz=start_hz, end_hz=end_hz,
            sweep_start_sample=float(start), ir_pre_s=0.075, ir_post_s=0.500,
        )
        report = assess_ess_harmonic_levels(
            recording, protocol, float(start), deconvolution,
            max_order=2, window_s=0.008,
        )
        return next(item for item in report.harmonics if item.order == 2)

    sweep_only = h2_level(sweep)
    mono_capture = h2_level(sweep + marker)
    assert np.isfinite(sweep_only.peak_level_db)
    assert np.isfinite(mono_capture.peak_level_db)
    # In this ideal direct-path synthetic case, both markers are temporally
    # separated from the H2 window. Their inverse-filter leakage must remain
    # negligible. This does not establish a bound for real acoustic paths.
    assert abs(mono_capture.peak_level_db - sweep_only.peak_level_db) < 0.01


def test_ess_harmonic_report_tracks_quadratic_distortion_without_claiming_thd():
    sample_rate = 48_000
    start_hz, end_hz = 100.0, 8_000.0
    protocol = build_protocol(ProtocolConfig(
        sample_rate=sample_rate, sweep_duration_s=2.5,
        sweep_start_hz=start_hz, sweep_end_hz=end_hz,
    ))
    start = protocol.sweep_start_sample
    excitation = protocol.stereo[
        start:start + protocol.sweep_length_samples, 0
    ]
    recording = np.zeros(protocol.stereo.shape[0], dtype=np.float64)
    recording[start:start + len(excitation)] = excitation + excitation ** 2
    deconvolution = deconvolve_log_sweep(
        recording, excitation, sample_rate=sample_rate,
        start_hz=start_hz, end_hz=end_hz,
        sweep_start_sample=float(start), ir_pre_s=0.075, ir_post_s=0.500,
    )
    report = assess_ess_harmonic_levels(
        recording, protocol, float(start), deconvolution,
        max_order=3, window_s=0.008,
    )
    by_order = {item.order: item for item in report.harmonics}
    assert report.diagnostic_only
    assert 2 in by_order and 3 in by_order
    assert np.isfinite(by_order[2].peak_level_db)
    assert np.isfinite(by_order[2].rms_level_db)
    expected_h2_fmax = min(end_hz, sample_rate / 4)
    expected_h2_fraction = np.log(expected_h2_fmax / start_hz) / np.log(end_hz / start_hz)
    assert by_order[2].usable_fmax_hz == expected_h2_fmax
    assert np.isclose(by_order[2].usable_sweep_fraction, expected_h2_fraction)
    expected_h3_fmax = min(end_hz, sample_rate / 6)
    expected_h3_fraction = np.log(expected_h3_fmax / start_hz) / np.log(end_hz / start_hz)
    assert by_order[3].usable_fmax_hz == expected_h3_fmax
    assert np.isclose(by_order[3].usable_sweep_fraction, expected_h3_fraction)


def test_ess_harmonic_report_shows_cubic_level_dependence():
    sample_rate = 48_000
    start_hz, end_hz = 100.0, 8_000.0
    h3_levels = []
    for sweep_level in (0.06, 0.12):
        protocol = build_protocol(ProtocolConfig(
            sample_rate=sample_rate, sweep_duration_s=1.5,
            sweep_start_hz=start_hz, sweep_end_hz=end_hz,
            sweep_level=sweep_level,
        ))
        start = protocol.sweep_start_sample
        excitation = protocol.stereo[
            start:start + protocol.sweep_length_samples, 0
        ]
        recording = np.zeros(protocol.stereo.shape[0], dtype=np.float64)
        recording[start:start + len(excitation)] = (
            excitation + 20.0 * excitation ** 3
        )
        deconvolution = deconvolve_log_sweep(
            recording, excitation, sample_rate=sample_rate,
            start_hz=start_hz, end_hz=end_hz,
            sweep_start_sample=float(start), ir_pre_s=0.075, ir_post_s=0.500,
        )
        report = assess_ess_harmonic_levels(
            recording, protocol, float(start), deconvolution,
            max_order=3, window_s=0.008,
        )
        third = next(item for item in report.harmonics if item.order == 3)
        h3_levels.append(third.peak_level_db)
    assert h3_levels[1] > h3_levels[0] + 4.0



def test_marker_pair_clock_estimate_is_stable_with_shared_delayed_reflection_path():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker = protocol.stereo[
        protocol.marker_1_sample:protocol.marker_1_sample + protocol.marker_length_samples, 1
    ]
    separation = 120_000
    first = 8_000
    # Both reference markers traverse the same linear path: a direct arrival
    # plus two delayed reflections. This must not masquerade as sample-clock drift.
    path = np.zeros(721)
    path[0] = 1.0
    path[173] = 0.42
    path[720] = 0.18
    received = np.convolve(marker, path)
    recording = np.zeros(first + separation + len(received) + 2_000)
    recording[first:first + len(received)] += received
    second = first + separation
    recording[second:second + len(received)] += received
    detected = detect_two_markers(
        recording, marker,
        expected_separation_samples=separation,
        expected_first_marker_sample=first,
        first_marker_search_radius_samples=100,
        max_separation_error_ppm=100,
    )
    estimate = estimate_clock_drift(detected, separation)
    assert abs(estimate.drift_ppm) < 1.0


def test_marker_pair_path_delay_change_is_seen_as_clock_error_and_rejected_by_quality_gate():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker = protocol.stereo[
        protocol.marker_1_sample:protocol.marker_1_sample + protocol.marker_length_samples, 1
    ]
    first = 2_000
    separation = 6_000
    path_change = 24
    recording = np.zeros(first + separation + path_change + len(marker) + 1_000)
    recording[first:first + len(marker)] = marker
    second = first + separation + path_change
    recording[second:second + len(marker)] = marker
    # A pure acoustic-path latency change is indistinguishable from clock drift
    # with only two identical markers. The conservative drift gate must reject
    # the resulting apparent 4000 ppm error rather than claim to identify cause.
    detected = detect_two_markers(
        recording, marker,
        expected_separation_samples=separation,
        expected_first_marker_sample=first,
        first_marker_search_radius_samples=100,
        max_separation_error_ppm=10_000,
    )
    estimate = estimate_clock_drift(detected, separation)
    assert estimate.drift_ppm == pytest.approx(path_change / separation * 1_000_000)
    quality = assess_capture_quality(
        recording, estimate, max_abs_drift_ppm=2_000
    )
    assert not quality.accepted
    assert "clock drift" in quality.reasons[0]



def test_end_to_end_capture_converts_44100_native_rate_before_residual_clock_estimation():
    playback_rate = 48_000
    capture_rate = 44_100
    residual_drift = 1.0003
    protocol = build_protocol(ProtocolConfig(
        sample_rate=playback_rate,
        sweep_duration_s=1.0,
        sweep_start_hz=100.0,
        sweep_end_hz=18_000.0,
        marker_gap_s=0.1,
    ))
    reference_ir = np.zeros(180)
    reference_ir[100] = 0.8
    target_ir = np.zeros(512)
    target_ir[240] = 1.0
    target_ir[420] = 0.25
    reference_path = np.convolve(protocol.stereo[:, 1], reference_ir)
    target_path = np.convolve(protocol.stereo[:, 0], target_ir)
    playback_capture = np.zeros(max(len(reference_path), len(target_path)))
    playback_capture[:len(reference_path)] += reference_path
    playback_capture[:len(target_path)] += target_path
    playback_capture = np.pad(playback_capture, (0, 1000))

    nominal_ratio = capture_rate / playback_rate
    actual_capture_per_playback_sample = nominal_ratio * residual_drift
    source_positions = (
        np.arange(int((len(playback_capture) - 1) * actual_capture_per_playback_sample) + 1)
        / actual_capture_per_playback_sample
    )
    native_capture = _sample_fractional_positions(playback_capture, source_positions)
    native_capture = np.pad(native_capture, (250, 0))

    result = analyze_capture(
        native_capture,
        protocol,
        capture_sample_rate=capture_rate,
        ir_pre_s=0.010,
        ir_post_s=0.050,
        fft_length=131_072,
    )
    assert result.capture_sample_rate_hz == capture_rate
    assert result.nominal_capture_to_playback_ratio == pytest.approx(nominal_ratio)
    assert abs(result.clock_estimate.drift_ppm - 300.0) < 3.0
    assert result.quality_report.accepted
    assert result.frf is not None
    assert result.capture_quality_ready
    measured_delay = (
        result.deconvolution.detected_peak_sample
        - result.deconvolution.expected_linear_peak_sample
    )
    assert abs(measured_delay - 140.0) < 0.08


def test_capture_sample_rate_must_cover_the_requested_sweep_nyquist_band():
    protocol = build_protocol(ProtocolConfig(
        sample_rate=48_000,
        sweep_duration_s=1.0,
        sweep_start_hz=100.0,
        sweep_end_hz=18_000.0,
        marker_gap_s=0.1,
    ))
    with pytest.raises(ValueError, match="Nyquist"):
        analyze_capture(np.zeros(10_000), protocol, capture_sample_rate=32_000)



def test_capture_sample_rate_must_also_cover_the_timing_marker_band():
    protocol = build_protocol(ProtocolConfig(
        sample_rate=48_000,
        sweep_duration_s=1.0,
        sweep_start_hz=100.0,
        sweep_end_hz=3_000.0,
        marker_start_hz=3_600.0,
        marker_end_hz=5_000.0,
        marker_gap_s=0.1,
    ))
    with pytest.raises(ValueError, match="timing-marker"):
        analyze_capture(np.zeros(10_000), protocol, capture_sample_rate=8_000)


@pytest.mark.parametrize("capture_rate", [True, 7_999, 48_000.0])
def test_capture_sample_rate_argument_rejects_non_integer_or_out_of_range(capture_rate):
    protocol = build_protocol(ProtocolConfig(
        sample_rate=48_000,
        sweep_duration_s=1.0,
        sweep_start_hz=100.0,
        sweep_end_hz=18_000.0,
        marker_gap_s=0.1,
    ))
    with pytest.raises(ValueError, match="capture_sample_rate"):
        analyze_capture(np.zeros(10_000), protocol, capture_sample_rate=capture_rate)



@pytest.mark.parametrize("capture_rate,playback_rate", [
    (44_100, 48_000),
    (48_000, 44_100),
    (96_000, 48_000),
    (192_000, 48_000),
])
def test_nominal_sample_rate_conversion_preserves_20khz_passband(capture_rate, playback_rate):
    frequency = 20_000.0
    sample_count = capture_rate
    source_time = np.arange(sample_count, dtype=np.float64) / capture_rate
    source = np.sin(2.0 * np.pi * frequency * source_time)
    converted = resample_nominal_sample_rate(
        source, capture_rate, playback_rate,
    )
    output_time = np.arange(len(converted), dtype=np.float64) / playback_rate
    expected = np.sin(2.0 * np.pi * frequency * output_time)
    interior = slice(500, -500)
    amplitude = np.sqrt(2.0 * np.mean(np.square(converted[interior])))
    amplitude_error_db = 20.0 * np.log10(amplitude)
    assert abs(amplitude_error_db) < 0.01
    assert np.sqrt(np.mean(np.square(converted[interior] - expected[interior]))) < 0.001


def test_nominal_sample_rate_converter_rejects_extreme_rate_ratio():
    with pytest.raises(ValueError, match="ratio"):
        resample_nominal_sample_rate(np.zeros(100), 192_000, 8_000)


def test_capture_sample_rate_requires_filter_passband_margin_below_nyquist():
    protocol = build_protocol(ProtocolConfig(
        sample_rate=48_000,
        sweep_duration_s=1.0,
        sweep_start_hz=100.0,
        sweep_end_hz=20_000.0,
        marker_gap_s=0.1,
    ))
    with pytest.raises(ValueError, match="94%"):
        analyze_capture(np.zeros(10_000), protocol, capture_sample_rate=42_000)



def test_stereo_group_protocol_uses_identical_synchronized_sweeps_and_right_markers():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3), sweep_channel="both")
    sweep = protocol.stereo[protocol.sweep_start_sample:protocol.sweep_start_sample + protocol.sweep_length_samples]
    assert np.array_equal(sweep[:, 0], sweep[:, 1])
    assert np.any(sweep[:, 0]) and np.any(sweep[:, 1])
    for marker_start in (protocol.marker_1_sample, protocol.marker_2_sample):
        marker = protocol.stereo[marker_start:marker_start + protocol.marker_length_samples]
        assert np.count_nonzero(marker[:, 0]) == 0
        assert np.any(marker[:, 1])


def test_stereo_group_analysis_rejects_mismatched_channel_excitation():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3), sweep_channel="both")
    stereo = protocol.stereo.copy()
    stereo[protocol.sweep_start_sample + 100, 1] *= 0.5
    with pytest.raises(ValueError, match="identical synchronized excitation"):
        replace(protocol, stereo=stereo)



def test_stereo_group_sweep_frf_equals_sum_of_individual_channel_frfs():
    config = ProtocolConfig(sweep_duration_s=1.0)
    left_path = np.zeros(420, dtype=np.float64)
    right_path = np.zeros(420, dtype=np.float64)
    left_path[145] = 0.72
    right_path[173] = 0.61

    def capture(protocol):
        left = np.convolve(protocol.stereo[:, 0], left_path)
        right = np.convolve(protocol.stereo[:, 1], right_path)
        return left + right

    def measure(channel):
        protocol = build_protocol(config, sweep_channel=channel)
        result = analyze_capture(
            capture(protocol), protocol,
            min_marker_peak=0.05,
            min_broadband_snr_db=0.0,
            min_frequency_band_snr_db=0.0,
        )
        assert result.frf is not None, result.quality.reasons
        return result.frf

    left = measure("left")
    right = measure("right")
    combined = measure("both")
    common = left.valid_bins & right.valid_bins & combined.valid_bins
    assert np.count_nonzero(common) > 20
    predicted = left.transfer[common] + right.transfer[common]
    residual = combined.transfer[common] - predicted
    relative_rms = np.sqrt(np.mean(np.abs(residual) ** 2)) / np.sqrt(np.mean(np.abs(predicted) ** 2))
    assert relative_rms < 2e-3


def test_protocol_signal_owns_immutable_stereo_buffer():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3), sweep_channel="both")
    with pytest.raises(ValueError):
        protocol.stereo[protocol.sweep_start_sample, 0] = 0.0
    with pytest.raises(ValueError):
        protocol.stereo.setflags(write=True)


def test_protocol_signal_copies_caller_buffer_before_freezing_it():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3), sweep_channel="both")
    caller_buffer = protocol.stereo.copy()
    copied = replace(protocol, stereo=caller_buffer)
    probe_sample = copied.sweep_start_sample + 100
    assert copied.stereo[probe_sample, 0] != 0.0
    caller_buffer[probe_sample, 0] = 0.0
    assert copied.stereo[probe_sample, 0] != 0.0
    with pytest.raises(ValueError):
        copied.stereo.setflags(write=True)


@pytest.mark.parametrize("field,value", [
    ("marker_2_sample", 1),
    ("marker_post_gap_samples", 1),
    ("sweep_length_samples", 1),
    ("sweep_start_frequency_hz", 24_000.0),
])
def test_protocol_signal_rejects_inconsistent_timing_and_frequency_metadata(field, value):
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3), sweep_channel="both")
    with pytest.raises(ValueError):
        replace(protocol, **{field: value})


def test_protocol_signal_rejects_different_reference_marker_waveforms():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    altered = protocol.stereo.copy()
    second = protocol.marker_2_sample
    altered[second + 10, 1] *= 0.5
    with pytest.raises(ValueError, match="reference markers"):
        replace(protocol, stereo=altered)


def test_protocol_signal_rejects_undeclared_audio_outside_marker_and_sweep_windows():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3), sweep_channel="both")
    altered = protocol.stereo.copy()
    altered[10, 0] = 0.001
    with pytest.raises(ValueError, match="outside marker and sweep"):
        replace(protocol, stereo=altered)


def test_phase_unwrap_restarts_at_each_contiguous_valid_frequency_run():
    true_phase = np.array([0.0, 90.0, 170.0, 200.0, 230.0, 260.0, 350.0, 440.0])
    transfer = np.exp(1j * np.deg2rad(true_phase))
    valid = np.array([True, True, True, False, False, True, True, True])

    phase = _unwrap_phase_by_valid_runs(transfer, valid)

    np.testing.assert_allclose(phase[:3], [0.0, 90.0, 170.0], atol=1e-10)
    # The second run starts on its own principal branch (-100°), rather than
    # being falsely connected through the invalid gap to the first run (+260°).
    np.testing.assert_allclose(phase[5:], [-100.0, -10.0, 80.0], atol=1e-10)
    assert np.isnan(phase[3:5]).all()


def test_phase_unwrap_rejects_malformed_validity_mask():
    transfer = np.ones(8, dtype=np.complex128)
    with pytest.raises(ValueError, match="matching 1D arrays"):
        _unwrap_phase_by_valid_runs(transfer, np.ones(8, dtype=np.int8))
    with pytest.raises(ValueError, match="matching 1D arrays"):
        _unwrap_phase_by_valid_runs(transfer, np.ones(7, dtype=bool))


def test_later_snr_mask_restarts_phase_and_marks_all_invalid_frf_values_nan():
    true_phase = np.array([0.0, 90.0, 170.0, 200.0, 230.0, 260.0, 350.0, 440.0])
    transfer = np.exp(1j * np.deg2rad(true_phase))
    base_valid = np.ones(8, dtype=bool)
    frf = ComplexFrequencyResponse(
        frequencies_hz=np.arange(8, dtype=float) + 100.0,
        transfer=transfer,
        magnitude_db=np.zeros(8),
        phase_deg=np.rad2deg(np.unwrap(np.angle(transfer))),
        time_origin_samples=12.5,
        valid_bins=base_valid,
    )
    snr_valid = np.array([True, True, True, False, False, True, True, True])

    masked = _apply_additional_frf_validity_mask(frf, snr_valid)

    np.testing.assert_allclose(masked.phase_deg[:3], [0.0, 90.0, 170.0], atol=1e-10)
    np.testing.assert_allclose(masked.phase_deg[5:], [-100.0, -10.0, 80.0], atol=1e-10)
    assert np.isnan(masked.transfer[3:5].real).all()
    assert np.isnan(masked.transfer[3:5].imag).all()
    assert np.isnan(masked.magnitude_db[3:5]).all()
    assert np.isnan(masked.phase_deg[3:5]).all()
    assert masked.time_origin_samples == pytest.approx(12.5)


def test_later_frf_mask_rejects_non_boolean_or_mismatched_mask():
    frf = ComplexFrequencyResponse(
        frequencies_hz=np.arange(8, dtype=float) + 100.0,
        transfer=np.ones(8, dtype=np.complex128),
        magnitude_db=np.zeros(8),
        phase_deg=np.zeros(8),
        time_origin_samples=0.0,
        valid_bins=np.ones(8, dtype=bool),
    )
    with pytest.raises(ValueError, match="matching shapes"):
        _apply_additional_frf_validity_mask(frf, np.ones(8, dtype=np.int8))
    with pytest.raises(ValueError, match="matching shapes"):
        _apply_additional_frf_validity_mask(frf, np.ones(7, dtype=bool))



@pytest.mark.parametrize(
    "frequency, uncertainty_samples, sample_rate, expected",
    [
        (1_000.0, 1.0, 48_000.0, 7.5),
        (10_000.0, 0.25, 48_000.0, 18.75),
        (20_000.0, 0.0, 48_000.0, 0.0),
    ],
)
def test_timing_uncertainty_maps_to_phase_error_bound(
    frequency, uncertainty_samples, sample_rate, expected
):
    from awave_phasealign.signal_protocol import timing_uncertainty_phase_degrees

    assert timing_uncertainty_phase_degrees(
        frequency, uncertainty_samples, sample_rate
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "frequency, uncertainty_samples, sample_rate",
    [
        (0.0, 1.0, 48_000.0),
        (24_001.0, 1.0, 48_000.0),
        (1_000.0, -0.1, 48_000.0),
        (1_000.0, 1.0, 0.0),
        (float("nan"), 1.0, 48_000.0),
    ],
)
def test_timing_uncertainty_rejects_invalid_inputs(
    frequency, uncertainty_samples, sample_rate
):
    from awave_phasealign.signal_protocol import timing_uncertainty_phase_degrees

    with pytest.raises(ValueError):
        timing_uncertainty_phase_degrees(
            frequency, uncertainty_samples, sample_rate
        )



def test_marker_timing_repeatability_under_independent_capture_noise():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker = protocol.stereo[
        protocol.marker_1_sample:protocol.marker_1_sample + protocol.marker_length_samples, 1
    ]
    first_position, second_position = 2_500, 8_500
    marker_rms = float(np.sqrt(np.mean(marker * marker)))
    noise_std = marker_rms * 0.10
    positions = []
    peaks = []
    for seed in range(12):
        recording = np.zeros(13_000, dtype=np.float64)
        recording[first_position:first_position + len(marker)] += marker
        recording[second_position:second_position + len(marker)] += marker
        recording += np.random.default_rng(seed).normal(0.0, noise_std, len(recording))
        detected = detect_two_markers(
            recording,
            marker,
            expected_separation_samples=second_position - first_position,
            expected_first_marker_sample=first_position,
            first_marker_search_radius_samples=500,
        )
        positions.append(detected[0].sample_position)
        peaks.extend((detected[0].normalized_peak, detected[1].normalized_peak))

    # Synthetic repeatability only: this does not establish a hardware accuracy
    # specification or a universal noise threshold for in-car measurements.
    assert max(abs(position - first_position) for position in positions) < 0.25
    assert min(peaks) > 0.20
    assert np.std(positions, ddof=1) < 0.10



@pytest.mark.parametrize("noise_ratio", [0.03, 0.10, 0.20])
@pytest.mark.parametrize("noise_filter", [
    np.array([1.0]),
    np.array([1.0, 0.5, 0.25]),
    np.array([1.0, -0.8]),
])
def test_marker_pair_timing_with_noise_spectrum_and_shared_multipath(
    noise_ratio, noise_filter,
):
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker = protocol.stereo[
        protocol.marker_1_sample:protocol.marker_1_sample + protocol.marker_length_samples, 1
    ]
    first_position, second_position = 2_500, 8_500
    separation = second_position - first_position

    # A fixed linear reference path: direct arrival and two delayed reflections.
    path = np.zeros(721, dtype=np.float64)
    path[0] = 1.0
    path[173] = 0.42
    path[720] = 0.18
    received = np.convolve(marker, path)
    marker_rms = float(np.sqrt(np.mean(received * received)))
    noise_filter = np.asarray(noise_filter, dtype=np.float64)
    errors = []
    peak_scores = []

    for seed in range(5):
        recording = np.zeros(13_000, dtype=np.float64)
        recording[first_position:first_position + len(received)] += received
        recording[second_position:second_position + len(received)] += received
        white = np.random.default_rng(seed + 100).normal(0.0, 1.0, len(recording))
        colored = np.convolve(white, noise_filter, mode="same")
        colored /= max(float(np.std(colored)), np.finfo(np.float64).tiny)
        recording += colored * marker_rms * noise_ratio

        detected = detect_two_markers(
            recording,
            marker,
            expected_separation_samples=separation,
            expected_first_marker_sample=first_position,
            first_marker_search_radius_samples=100,
            max_separation_error_ppm=100,
        )
        errors.append(
            (detected[1].sample_position - detected[0].sample_position) - separation
        )
        peak_scores.extend((detected[0].normalized_peak, detected[1].normalized_peak))

    # The relative interval should remain stable when both markers share the
    # same linear multipath response. This is a synthetic bound, not a hardware
    # timing-accuracy or universal in-car SNR specification.
    assert max(abs(error) for error in errors) < 1.0
    assert min(peak_scores) > 0.20


@pytest.mark.parametrize("clock_ratio", [0.9996, 1.0, 1.0004])
@pytest.mark.parametrize("capture_offset", [137.25, 811.75])
def test_marker_clock_estimate_recovers_fractional_clock_scale_and_capture_offset(
    clock_ratio, capture_offset,
):
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=5.5))
    playback = np.sum(protocol.stereo, axis=1)
    capture_length = int(np.ceil(
        (len(playback) - 1) * clock_ratio + capture_offset
    )) + 257
    capture_positions = (
        np.arange(capture_length, dtype=np.float64) - capture_offset
    ) / clock_ratio
    recording = np.zeros(capture_length, dtype=np.float64)
    # The protocol is silent in its leading/trailing guards. Avoid asking the
    # finite-support sinc interpolator to evaluate outside its valid support.
    interior = (
        (capture_positions >= 32)
        & (capture_positions <= len(playback) - 32)
    )
    recording[interior] = _sample_fractional_positions(
        playback, capture_positions[interior]
    )

    marker = protocol.stereo[
        protocol.marker_1_sample:
        protocol.marker_1_sample + protocol.marker_length_samples, 1
    ]
    marker_rms = float(np.sqrt(np.mean(marker * marker)))
    seed = int(round(capture_offset * 10)) + int(round(clock_ratio * 1_000_000))
    recording += np.random.default_rng(seed).normal(
        0.0, marker_rms * 0.02, len(recording)
    )

    detected = detect_two_markers(
        recording,
        marker,
        expected_separation_samples=protocol.marker_separation_samples,
        expected_first_marker_sample=protocol.marker_1_sample,
        first_marker_search_radius_samples=2_500,
        max_separation_error_ppm=1_000,
    )
    estimate = estimate_clock_drift(detected, protocol.marker_separation_samples)
    expected_first = capture_offset + clock_ratio * protocol.marker_1_sample

    # Synthetic constant-clock-scale model: capture offset affects absolute
    # marker positions but must cancel from the inter-marker clock estimate.
    assert abs(detected[0].sample_position - expected_first) < 0.10
    assert abs(estimate.capture_samples_per_playback_sample - clock_ratio) < 2e-6
    assert abs(estimate.drift_ppm - (clock_ratio - 1.0) * 1_000_000) < 2.0
    assert min(detected[0].normalized_peak, detected[1].normalized_peak) > 0.20


def test_scaled_marker_template_must_improve_each_marker_independently():
    # A better worst-case score is not enough: one marker must not get a worse
    # fit merely because the other marker improves by a larger amount.
    assert not _both_marker_fits_improved((0.99, 0.90), (0.91, 0.92))
    assert _both_marker_fits_improved((0.90, 0.90), (0.91, 0.92))
    assert not _both_marker_fits_improved((0.90, 0.90), (0.91, 0.90001))


def test_marker_detector_rejects_noise_without_a_reference_marker():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker = protocol.stereo[
        protocol.marker_1_sample:protocol.marker_1_sample + protocol.marker_length_samples, 1
    ]
    recording = np.random.default_rng(2026).normal(0.0, 0.1, 20_000)
    with pytest.raises(ValueError, match="first marker not detected reliably"):
        detect_two_markers(
            recording,
            marker,
            expected_separation_samples=8_000,
            expected_first_marker_sample=5_000,
            first_marker_search_radius_samples=1_000,
            min_normalized_peak=0.20,
        )

def test_marker_detector_rejects_reference_path_change_between_markers():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker = protocol.stereo[
        protocol.marker_1_sample:
        protocol.marker_1_sample + protocol.marker_length_samples, 1
    ]
    first_position = 2200
    path_change_samples = 24
    second_position = first_position + protocol.marker_separation_samples + path_change_samples
    recording = np.zeros(second_position + len(marker) + 100)
    recording[first_position:first_position + len(marker)] = marker
    recording[second_position:second_position + len(marker)] = marker

    with pytest.raises(ValueError, match="timing marker path changed|alignment is ambiguous"):
        detect_two_markers(
            recording,
            marker,
            expected_separation_samples=protocol.marker_separation_samples,
            expected_first_marker_sample=first_position,
            first_marker_search_radius_samples=20,
            max_separation_error_ppm=2_000,
        )
