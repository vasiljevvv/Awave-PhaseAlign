import pytest

from awave_phasealign.level_calibration import (
    LevelCalibrationConfig, LevelProbeReport, calibrate_playback_level,
    calibration_is_reusable,
)


def _report(level, peak=-18.0, snr=32.0, clipping=0.0, stable=True):
    return LevelProbeReport(
        playback_level_dbfs=level,
        captured_peak_dbfs=peak,
        signal_rms_dbfs=peak - 9.0,
        noise_rms_dbfs=peak - 9.0 - snr,
        snr_db=snr,
        clipping_fraction=clipping,
        stable=stable,
    )


def test_calibration_selects_first_stable_level_inside_peak_and_snr_window():
    calls = []
    def probe(level):
        calls.append(level)
        return _report(level, peak=level + 18.0)
    result = calibrate_playback_level(probe, context_fingerprint="mic|dac|48k|speaker-L")
    assert result.accepted
    assert result.selected_level_dbfs == -36.0
    assert result.probe_count == 1
    assert calls == [-36.0]


def test_calibration_steps_up_when_capture_peak_and_snr_are_too_low():
    def probe(level):
        peak = level + 12.0
        return _report(level, peak=peak, snr=peak + 48.0)
    result = calibrate_playback_level(
        probe, context_fingerprint="context",
        config=LevelCalibrationConfig(initial_level_dbfs=-42.0),
    )
    assert result.accepted
    assert result.selected_level_dbfs == -36.0
    assert [r.playback_level_dbfs for r in result.reports] == [-42.0, -39.0, -36.0]


def test_calibration_steps_down_after_clipping_and_never_accepts_clipped_probe():
    def probe(level):
        if level > -36:
            return _report(level, peak=-2.0, clipping=0.01)
        return _report(level, peak=-18.0)
    result = calibrate_playback_level(
        probe, context_fingerprint="context",
        config=LevelCalibrationConfig(initial_level_dbfs=-30.0),
    )
    assert result.accepted
    assert result.selected_level_dbfs == -36.0
    assert result.reports[0].clipping_fraction > 0


def test_calibration_rejects_unstable_capture_without_increasing_level():
    calls = []
    def probe(level):
        calls.append(level)
        return _report(level, peak=-30.0, snr=10.0, stable=False)
    result = calibrate_playback_level(probe, context_fingerprint="context")
    assert not result.accepted
    assert result.selected_level_dbfs is None
    assert calls == [-36.0]
    assert any("unstable" in reason for reason in result.reasons)


def test_calibration_rejects_when_snr_is_insufficient_at_peak_ceiling():
    calls = []
    def probe(level):
        calls.append(level)
        return _report(level, peak=-15.0, snr=12.0)
    result = calibrate_playback_level(probe, context_fingerprint="context")
    assert not result.accepted
    assert calls == [-36.0]
    assert any("SNR is inadequate" in reason for reason in result.reasons)


def test_calibration_rejects_when_no_level_is_found_before_maximum():
    def probe(level):
        return _report(level, peak=-50.0, snr=5.0)
    result = calibrate_playback_level(
        probe, context_fingerprint="context",
        config=LevelCalibrationConfig(max_probes=2),
    )
    assert not result.accepted
    assert result.probe_count == 2
    assert any("maximum calibration" in reason for reason in result.reasons)


def test_calibration_rejects_malformed_probe_report():
    with pytest.raises(TypeError):
        calibrate_playback_level(lambda level: None, context_fingerprint="context")
    with pytest.raises(ValueError):
        calibrate_playback_level(
            lambda level: _report(level + 1), context_fingerprint="context"
        )


def test_calibration_context_fingerprint_prevents_stale_reuse():
    result = calibrate_playback_level(
        lambda level: _report(level), context_fingerprint="mic-A|dac-A|48k|left"
    )
    assert calibration_is_reusable(result, context_fingerprint="mic-A|dac-A|48k|left")
    assert not calibration_is_reusable(result, context_fingerprint="mic-A|dac-A|48k|right")
    assert not calibration_is_reusable(result, context_fingerprint="mic-B|dac-A|48k|left")


def test_failed_calibration_is_never_reusable():
    result = calibrate_playback_level(
        lambda level: _report(level, stable=False), context_fingerprint="context"
    )
    assert not calibration_is_reusable(result, context_fingerprint="context")


def test_config_validation_rejects_invalid_bounds_and_probe_counts():
    with pytest.raises(ValueError):
        LevelCalibrationConfig(min_level_dbfs=-20, initial_level_dbfs=-36).validate()
    with pytest.raises(ValueError):
        LevelCalibrationConfig(max_probes=0).validate()
    with pytest.raises(ValueError):
        LevelCalibrationConfig(step_db=0).validate()
    with pytest.raises(ValueError):
        LevelCalibrationConfig(max_level_dbfs=1).validate()
    with pytest.raises(ValueError):
        LevelCalibrationConfig(target_peak_max_dbfs=1).validate()


def test_probe_report_rejects_overrange_digital_peaks_and_rms():
    with pytest.raises(ValueError, match="peaks"):
        _report(-12, peak=0.1).validate()
    with pytest.raises(ValueError, match="RMS"):
        LevelProbeReport(-12, -3, 0.1, -60, 57, 0, True).validate()


def test_probe_report_requires_boolean_stability_flag():
    with pytest.raises(ValueError, match="stable"):
        LevelProbeReport(-12, -18, -27, -60, 33, 0, 1).validate()
