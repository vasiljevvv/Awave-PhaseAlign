import numpy as np
import pytest

from awave_phasealign.signal_protocol import ProtocolConfig, build_protocol, detect_two_markers


def test_second_marker_search_rejects_marker_like_transient_outside_clock_bound():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker = protocol.stereo[
        protocol.marker_1_sample:
        protocol.marker_1_sample + protocol.marker_length_samples,
        1,
    ]
    first = 1_000
    expected_separation = 4_000
    recording = np.zeros(7_000, dtype=np.float64)
    recording[first:first + len(marker)] = marker

    # A marker-shaped echo/transient 2.5% late is inside the old 3% search
    # window, but far outside any accepted 2,000 ppm clock-rate deviation.
    false_second = first + expected_separation + 100
    recording[false_second:false_second + len(marker)] = marker

    with pytest.raises(ValueError, match="second marker not detected reliably"):
        detect_two_markers(
            recording,
            marker,
            expected_separation_samples=expected_separation,
            expected_first_marker_sample=first,
            first_marker_search_radius_samples=0,
            max_separation_error_ppm=2_000.0,
        )


def test_second_marker_search_accepts_marker_at_configured_clock_limit():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker = protocol.stereo[
        protocol.marker_1_sample:
        protocol.marker_1_sample + protocol.marker_length_samples,
        1,
    ]
    first = 1_000
    expected_separation = 4_000
    actual_separation = expected_separation + 8
    recording = np.zeros(7_000, dtype=np.float64)
    recording[first:first + len(marker)] = marker
    second = first + actual_separation
    recording[second:second + len(marker)] = marker

    detected = detect_two_markers(
        recording,
        marker,
        expected_separation_samples=expected_separation,
        expected_first_marker_sample=first,
        first_marker_search_radius_samples=0,
        max_separation_error_ppm=2_000.0,
    )
    assert abs(detected[1].sample_position - second) < 0.02


def test_marker_separation_clock_bound_must_be_finite_and_positive():
    protocol = build_protocol(ProtocolConfig(sweep_duration_s=0.3))
    marker = protocol.stereo[
        protocol.marker_1_sample:
        protocol.marker_1_sample + protocol.marker_length_samples,
        1,
    ]
    recording = np.zeros(7_000, dtype=np.float64)
    for position in (1_000, 5_000):
        recording[position:position + len(marker)] = marker

    for invalid in (0.0, -1.0, float("nan"), float("inf"), 100_001.0):
        with pytest.raises(ValueError, match="max_separation_error_ppm"):
            detect_two_markers(
                recording,
                marker,
                expected_separation_samples=4_000,
                expected_first_marker_sample=1_000,
                first_marker_search_radius_samples=0,
                max_separation_error_ppm=invalid,
            )
