import numpy as np
import pytest
from awave_phasealign.signal_protocol import (
    ProtocolConfig, build_protocol, detect_two_markers, estimate_clock_drift,
    resample_to_playback_clock, assess_capture_quality,
)
from awave_phasealign.workflow import MeasurementWorkflow, MeasurementState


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


def test_right_reference_measurement_routes_sweep_to_right_output():
    p = build_protocol(ProtocolConfig(sweep_duration_s=0.3), sweep_channel="right")
    sweep_slice = slice(p.sweep_start_sample, p.marker_2_sample)
    assert np.count_nonzero(p.stereo[sweep_slice, 0]) == 0
    assert np.count_nonzero(p.stereo[sweep_slice, 1]) > 0


def test_marker_detection_and_clock_drift_estimation():
    p, marker, capture = _fixture_capture()
    markers = detect_two_markers(
        capture, marker, expected_separation_samples=p.marker_separation_samples,
        expected_first_marker_sample=p.marker_1_sample, first_marker_search_radius_samples=6_000,
    )
    estimate = estimate_clock_drift(markers, p.marker_separation_samples)
    assert abs(estimate.drift_ppm - 350) < 50


def test_resampling_compensates_clock_scale():
    x = np.sin(2 * np.pi * np.arange(10000) / 100)
    ratio = 1.0008
    stretched = np.interp(np.arange(int(len(x) * ratio)) / ratio, np.arange(len(x)), x)
    corrected = resample_to_playback_clock(stretched, ratio)
    assert len(corrected) == len(x)
    assert np.sqrt(np.mean((corrected - x) ** 2)) < 0.002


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
    w.capture_finished()
    w.quality_result(True)
    w.analysis_finished(True)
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
    w.capture_finished()
    w.quality_result(False)
    assert w.state is MeasurementState.RETRY
    w.restart_after_retry()
    assert w.state is MeasurementState.PREPARE_ROUTING
    assert not w.routing_confirmed
