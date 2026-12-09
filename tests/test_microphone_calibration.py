from __future__ import annotations

import numpy as np
import pytest

from awave_phasealign.microphone_calibration import (
    MicrophoneCalibrationError,
    parse_microphone_calibration,
    load_builtin_em01_calibration,
)
from awave_phasealign.signal_protocol import ComplexFrequencyResponse


def _curve(*, phase=True, orientation=0):
    rows = [
        "# orientation_deg=" + str(orientation),
        "# frequency_unit=Hz",
        "Frequency (Hz),Magnitude (dB)" + (",Phase (deg)" if phase else ""),
    ]
    values = [(20, 1.0, 10.0), (100, 2.0, 20.0), (1000, 3.0, 30.0), (10000, 4.0, 40.0)]
    for f, m, p in values:
        rows.append(f"{f},{m}" + (f",{p}" if phase else ""))
    return "\n".join(rows)


def test_parse_rew_xy_hz_db_header_used_by_em01_files():
    calibration = parse_microphone_calibration(
        "X    Y\nHz    dB\n20.7725947521866 0.4658213715343\n"
        "21.0605552492953 0.4178120500571\n21.3525076043729 0.3700881288920",
        source_name="2614211459_0.txt", orientation_deg=0,
    )
    assert calibration.frequency_range_hz == pytest.approx((20.7725947521866, 21.3525076043729))
    assert calibration.phase_deg is None
    assert calibration.sensitivity_dbfs_per_pa is None


def test_bundled_em01_orientation_curves_match_supplied_files():
    zero = load_builtin_em01_calibration(orientation_deg=0)
    ninety = load_builtin_em01_calibration(orientation_deg=90)
    assert len(zero.frequencies_hz) == len(ninety.frequencies_hz) == 500
    assert zero.frequency_range_hz == pytest.approx((20.7725947521866, 20000.7288629738))
    assert ninety.frequency_range_hz == pytest.approx(zero.frequency_range_hz)
    assert zero.frequencies_hz == ninety.frequencies_hz
    assert zero.source_sha256 == "9bc540cb72eb7d73aee89ba1285f052ae199c4d429c16db520860af28cabb0b1"
    assert ninety.source_sha256 == "3bad6c7c37e955ec5f27e3b690bc5ed61faf8e0956fc074dfa1fe7d6ec38d65a"
    assert zero.orientation_deg == 0 and ninety.orientation_deg == 90
    assert zero.phase_deg is None and ninety.phase_deg is None
    assert zero.sensitivity_dbfs_per_pa is None and ninety.sensitivity_dbfs_per_pa is None
    assert zero.magnitude_db != ninety.magnitude_db


def test_parse_magnitude_and_phase_calibration():
    calibration = parse_microphone_calibration(
        _curve(), source_name="EM-01_0deg.txt", orientation_deg=0,
    )
    assert calibration.orientation_deg == 0
    assert calibration.has_phase_correction
    assert calibration.frequency_range_hz == (20.0, 10000.0)
    assert len(calibration.source_sha256) == 64
    assert len(calibration.fingerprint) == 64


def test_parse_magnitude_only_calibration_does_not_invent_phase():
    calibration = parse_microphone_calibration(
        _curve(phase=False), source_name="EM-01.txt", orientation_deg=0,
    )
    assert calibration.phase_deg is None
    assert calibration.has_phase_correction is False


def test_fingerprint_binds_exact_bytes_and_orientation():
    text = _curve()
    zero = parse_microphone_calibration(text, source_name="a.txt", orientation_deg=0)
    ninety_text = text.replace("orientation_deg=0", "orientation_deg=90")
    ninety = parse_microphone_calibration(ninety_text, source_name="a.txt", orientation_deg=90)
    same = parse_microphone_calibration(text, source_name="renamed.txt", orientation_deg=0)
    assert zero.fingerprint == same.fingerprint
    assert zero.fingerprint != ninety.fingerprint
    assert zero.source_sha256 != ninety.source_sha256


def test_rejects_orientation_mismatch():
    with pytest.raises(MicrophoneCalibrationError, match="orientation"):
        parse_microphone_calibration(_curve(orientation=90), source_name="wrong.txt", orientation_deg=0)


@pytest.mark.parametrize("text", [
    "100,0\n50,0\n200,0",
    "100,0\n200,0\n200,1",
    "100,0\n200,0,2\n300,0",
    "0,0\n100,0\n200,0",
    "100,0\n200,nan\n300,0",
    "not a calibration file",
])
def test_rejects_malformed_frequency_tables(text):
    with pytest.raises(MicrophoneCalibrationError):
        parse_microphone_calibration(text, source_name="bad.txt", orientation_deg=0)


def test_interpolation_is_log_frequency_and_forbids_extrapolation():
    calibration = parse_microphone_calibration(
        _curve(), source_name="curve.txt", orientation_deg=0,
    )
    magnitude, phase = calibration.interpolate(np.array([20.0, 1000.0, 10000.0]))
    assert magnitude.tolist() == pytest.approx([1.0, 3.0, 4.0])
    assert phase.tolist() == pytest.approx([10.0, 30.0, 40.0])
    with pytest.raises(MicrophoneCalibrationError, match="extrapolation"):
        calibration.interpolate(np.array([10.0, 100.0]))


def test_correct_response_divides_complex_microphone_response():
    calibration = parse_microphone_calibration(
        _curve(), source_name="curve.txt", orientation_deg=0,
    )
    frequencies = np.array([100.0, 1000.0, 10000.0])
    measured = np.array([
        10 ** (2.0 / 20) * np.exp(1j * np.deg2rad(20.0)),
        10 ** (3.0 / 20) * np.exp(1j * np.deg2rad(30.0)),
        10 ** (4.0 / 20) * np.exp(1j * np.deg2rad(40.0)),
    ])
    response = ComplexFrequencyResponse(
        frequencies_hz=frequencies,
        transfer=measured,
        magnitude_db=20 * np.log10(np.abs(measured)),
        phase_deg=np.rad2deg(np.angle(measured)),
        time_origin_samples=12.5,
        valid_bins=np.ones(3, dtype=bool),
    )
    corrected = calibration.correct_response(response)
    assert corrected.magnitude_db == pytest.approx([0.0, 0.0, 0.0], abs=1e-10)
    assert corrected.phase_deg == pytest.approx([0.0, 0.0, 0.0], abs=1e-10)
    assert corrected.time_origin_samples == 12.5


def test_magnitude_only_calibration_preserves_measured_phase():
    calibration = parse_microphone_calibration(
        _curve(phase=False), source_name="curve.txt", orientation_deg=0,
    )
    frequencies = np.array([100.0, 1000.0, 10000.0])
    measured = np.array([1j, -1.0, -1j], dtype=np.complex128)
    response = ComplexFrequencyResponse(
        frequencies_hz=frequencies, transfer=measured,
        magnitude_db=np.zeros(3), phase_deg=np.array([90.0, 180.0, -90.0]),
        time_origin_samples=0.0, valid_bins=np.ones(3, dtype=bool),
    )
    corrected = calibration.correct_response(response)
    assert corrected.phase_deg == pytest.approx([90.0, 180.0, 270.0])
