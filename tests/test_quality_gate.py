from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from awave_phasealign.quality import (
    FrequencyBandSnr, FrequencyDependentSnrReport, SweepSnrReport,
)
from awave_phasealign.signal_protocol import ComplexFrequencyResponse, QualityReport
from awave_phasealign.quality_gate import evaluate_capture_quality


def _analysis(*, rejected_band=False, broadband_ok=True, protocol_ok=True,
              summary_override=None, ready=True):
    frequencies = np.linspace(100.0, 1000.0, 16)
    transfer = np.ones(16, dtype=np.complex128)
    frf = ComplexFrequencyResponse(
        frequencies_hz=frequencies, transfer=transfer,
        magnitude_db=np.zeros(16), phase_deg=np.zeros(16),
        time_origin_samples=0.0, valid_bins=np.ones(16, dtype=bool),
    )
    bands = (
        FrequencyBandSnr(100.0, 500.0, 25.0, 1.0, 0.001, True),
        FrequencyBandSnr(
            500.0, 1000.0, 8.0, 1.0, 0.1, False,
            "frequency-band SNR is below the configured minimum",
        ) if rejected_band else
        FrequencyBandSnr(500.0, 1000.0, 25.0, 1.0, 0.001, True),
    )
    summary = all(item.accepted for item in bands)
    if summary_override is not None:
        summary = summary_override
    frequency_report = FrequencyDependentSnrReport(
        bands=bands, accepted=summary, min_snr_db=15.0,
        reasons=() if summary else ("one or more bands rejected",),
    )
    quality = QualityReport(
        accepted=protocol_ok,
        reasons=() if protocol_ok else ("microphone recording is clipped",),
        clipping_fraction=0.0 if protocol_ok else 0.01,
        marker_1_peak=0.9, marker_2_peak=0.9, drift_ppm=0.0,
    )
    broadband = SweepSnrReport(
        snr_db=25.0 if broadband_ok else 5.0,
        signal_rms=0.1, noise_rms=0.001,
        signal_sample_count=1000, noise_sample_count=500,
        accepted=broadband_ok,
        reasons=() if broadband_ok else ("broadband SNR diagnostic below threshold",),
    )
    return SimpleNamespace(
        quality_report=quality, broadband_snr_report=broadband,
        frequency_snr_report=frequency_report, frf=frf,
        capture_quality_ready=ready,
    )


def test_quality_gate_accepts_clean_capture():
    report = evaluate_capture_quality(_analysis())
    assert report.accepted
    assert report.status == "accepted"
    assert report.usable_band_count == 2
    assert report.rejected_band_count == 0
    assert report.usable_frf_bin_count == 16


def test_quality_gate_keeps_valid_partial_band_capture_as_limited():
    report = evaluate_capture_quality(_analysis(rejected_band=True, summary_override=False))
    assert report.accepted
    assert report.status == "limited"
    assert report.usable_band_count == 1
    assert report.rejected_band_count == 1
    assert any("500-1000 Hz excluded" in item for item in report.warnings)


def test_quality_gate_rejects_protocol_failure_even_when_frf_exists():
    report = evaluate_capture_quality(_analysis(protocol_ok=False, ready=False))
    assert not report.accepted
    assert report.status == "rejected"
    assert any("clipped" in item for item in report.blockers)


def test_quality_gate_rejects_contradictory_frequency_report_summary():
    report = evaluate_capture_quality(_analysis(rejected_band=True, summary_override=True))
    assert not report.accepted
    assert any("contradicts" in item for item in report.blockers)


def test_broadband_snr_failure_is_warning_when_band_limited_frf_is_usable():
    report = evaluate_capture_quality(_analysis(broadband_ok=False))
    assert report.accepted
    assert report.status == "limited"
    assert any("broadband" in item for item in report.warnings)


def test_quality_gate_rejects_non_monotonic_frequency_grid():
    analysis = _analysis()
    analysis.frf.frequencies_hz[5] = analysis.frf.frequencies_hz[4]
    report = evaluate_capture_quality(analysis)
    assert not report.accepted
    assert any("strictly increasing" in item for item in report.blockers)


def test_quality_gate_rejects_non_boolean_validity_mask():
    analysis = _analysis()
    analysis.frf = replace(
        analysis.frf, valid_bins=analysis.frf.valid_bins.astype(int),
    )
    report = evaluate_capture_quality(analysis)
    assert not report.accepted
    assert any("mask must be boolean" in item for item in report.blockers)


def test_quality_gate_accepts_infinite_snr_when_quiet_window_is_exactly_silent():
    analysis = _analysis()
    band = analysis.frequency_snr_report.bands[0]
    analysis.frequency_snr_report = replace(
        analysis.frequency_snr_report,
        bands=(
            FrequencyBandSnr(
                band.low_hz, band.high_hz, float("inf"),
                1.0, 0.0, True,
            ),
            analysis.frequency_snr_report.bands[1],
        ),
    )
    report = evaluate_capture_quality(analysis)
    assert report.accepted
    assert report.status == "accepted"


def test_quality_gate_rejects_infinite_snr_with_nonzero_noise_power():
    analysis = _analysis()
    band = analysis.frequency_snr_report.bands[0]
    analysis.frequency_snr_report = replace(
        analysis.frequency_snr_report,
        bands=(
            FrequencyBandSnr(
                band.low_hz, band.high_hz, float("inf"),
                1.0, 0.001, True,
            ),
            analysis.frequency_snr_report.bands[1],
        ),
    )
    report = evaluate_capture_quality(analysis)
    assert not report.accepted
    assert any("inconsistent non-finite SNR" in item for item in report.blockers)


def test_quality_gate_rejects_invalid_frequency_band_power():
    analysis = _analysis()
    band = analysis.frequency_snr_report.bands[0]
    analysis.frequency_snr_report = replace(
        analysis.frequency_snr_report,
        bands=(
            FrequencyBandSnr(
                band.low_hz, band.high_hz, 25.0,
                float("nan"), 0.001, True,
            ),
            analysis.frequency_snr_report.bands[1],
        ),
    )
    report = evaluate_capture_quality(analysis)
    assert not report.accepted
    assert any("invalid signal/noise power" in item for item in report.blockers)


def test_quality_gate_rejects_overlapping_frequency_bands():
    analysis = _analysis()
    first, second = analysis.frequency_snr_report.bands
    analysis.frequency_snr_report = replace(
        analysis.frequency_snr_report,
        bands=(
            first,
            FrequencyBandSnr(
                400.0, second.high_hz, second.snr_db,
                second.signal_power, second.noise_power, second.accepted,
                second.reason,
            ),
        ),
    )
    report = evaluate_capture_quality(analysis)
    assert not report.accepted
    assert any("overlapping" in item for item in report.blockers)
