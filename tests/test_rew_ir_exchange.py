import json
from dataclasses import replace

import numpy as np
import pytest

from awave_phasealign.rew_ir_exchange import (
    build_rew_impulse_response, export_rew_ir_bundle,
    import_rew_ir_bundle, import_rew_wav,
)
from awave_phasealign.signal_protocol import (
    CaptureAnalysis, ClockEstimate, MarkerDetection, ProtocolConfig,
    QualityReport, SweepDeconvolution, build_protocol,
)
from awave_phasealign.quality import (
    FrequencyBandSnr, FrequencyDependentSnrReport, SweepSnrReport,
)


def _capture():
    protocol = build_protocol(
        ProtocolConfig(sample_rate=16_000, sweep_end_hz=7_000.0),
        sweep_channel="left",
    )
    ir = np.zeros(256, dtype=np.float64)
    ir[24] = 0.8
    expected_peak = float(protocol.sweep_start_sample + protocol.sweep_length_samples - 1)
    detected_peak = expected_peak + 24.5
    deconvolution = SweepDeconvolution(
        impulse_response=ir,
        reference_impulse_response=ir.copy(),
        ir_start_sample=detected_peak - 1200.0,
        expected_linear_peak_sample=expected_peak,
        detected_peak_sample=detected_peak,
        peak_value=0.8,
        inverse_filter=np.ones(64),
        sweep_start_hz=20.0,
        sweep_end_hz=7_000.0,
        sample_rate=16_000,
    )
    frequencies = np.geomspace(30.0, 7_000.0, 64)
    transfer = np.ones(64, dtype=np.complex128)
    from awave_phasealign.signal_protocol import ComplexFrequencyResponse
    frf = ComplexFrequencyResponse(
        frequencies_hz=frequencies, transfer=transfer,
        magnitude_db=np.zeros(64), phase_deg=np.zeros(64),
        time_origin_samples=0.0, valid_bins=np.ones(64, dtype=bool),
    )
    analysis = CaptureAnalysis(
        clock_estimate=ClockEstimate(
            1.00001, 10.0,
            MarkerDetection(protocol.marker_1_sample * 1.00001, 0.9),
            MarkerDetection(protocol.marker_2_sample * 1.00001, 0.88),
        ),
        quality_report=QualityReport(True, (), 0.0, 0.9, 0.88, 10.0),
        corrected_recording=np.zeros(len(protocol.stereo)),
        sweep_start_sample=float(protocol.sweep_start_sample),
        deconvolution=deconvolution,
        frf=frf,
        broadband_snr_report=SweepSnrReport(35.0, 0.1, 0.001, 1000, 100, True, ()),
        frequency_snr_report=FrequencyDependentSnrReport(
            (FrequencyBandSnr(30.0, 7_000.0, 35.0, 1.0, 0.001, True, None, 1.0),),
            True, 15.0, (),
        ),
        capture_sample_rate_hz=16_000,
        nominal_capture_to_playback_ratio=1.0,
    )
    return analysis, protocol


def test_build_ir_retains_fractional_timing_and_marker_reference():
    analysis, protocol = _capture()
    result = build_rew_impulse_response(analysis, protocol)
    assert result.sample_rate_hz == protocol.sample_rate
    assert result.detected_peak_sample == pytest.approx(result.expected_linear_peak_sample + 24.5)
    assert result.arrival_latency_samples == pytest.approx(24.5)
    assert result.marker_1_sample == pytest.approx(protocol.marker_1_sample)
    assert result.marker_2_sample == pytest.approx(protocol.marker_2_sample)
    assert result.timing_reference == "CH2_right_CDT"
    assert result.impulse_response.flags.writeable is False
    assert len(result.protocol_sha256) == 64


def test_wav_json_bundle_round_trip_preserves_ir_and_timing(tmp_path):
    analysis, protocol = _capture()
    original = build_rew_impulse_response(analysis, protocol)
    wav, sidecar = export_rew_ir_bundle(original, tmp_path / "CH1_repeat1.wav")
    restored = import_rew_ir_bundle(wav)
    assert sidecar == tmp_path / "CH1_repeat1.wav.json"
    np.testing.assert_allclose(restored.impulse_response, original.impulse_response, rtol=1e-7, atol=1e-8)
    assert restored.sample_rate_hz == original.sample_rate_hz
    assert restored.ir_start_sample == original.ir_start_sample
    assert restored.detected_peak_sample == original.detected_peak_sample
    assert restored.marker_1_sample == original.marker_1_sample
    assert restored.marker_2_sample == original.marker_2_sample
    assert restored.protocol_sha256 == original.protocol_sha256


def test_wav_tampering_invalidates_timing_sidecar(tmp_path):
    analysis, protocol = _capture()
    wav, _ = export_rew_ir_bundle(build_rew_impulse_response(analysis, protocol), tmp_path / "ir.wav")
    raw = bytearray(wav.read_bytes())
    raw[-1] ^= 0x01
    wav.write_bytes(raw)
    with pytest.raises(ValueError, match="SHA-256"):
        import_rew_ir_bundle(wav)


def test_external_wav_without_sidecar_is_not_timing_evidence(tmp_path):
    analysis, protocol = _capture()
    wav, _ = export_rew_ir_bundle(build_rew_impulse_response(analysis, protocol), tmp_path / "ir.wav")
    external = import_rew_wav(wav)
    assert external.timing_evidence is False
    assert external.sample_rate_hz == protocol.sample_rate
    with pytest.raises(ValueError, match="both WAV and its JSON sidecar"):
        import_rew_ir_bundle(tmp_path / "missing.wav")


def test_bundle_rejects_missing_or_inconsistent_sidecar_fields(tmp_path):
    analysis, protocol = _capture()
    wav, sidecar = export_rew_ir_bundle(build_rew_impulse_response(analysis, protocol), tmp_path / "ir.wav")
    manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    manifest.pop("marker_2_sample")
    sidecar.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required timing fields"):
        import_rew_ir_bundle(wav)


def test_build_ir_rejects_capture_without_accepted_quality_gate():
    analysis, protocol = _capture()
    rejected = replace(
        analysis,
        quality_report=replace(analysis.quality_report, accepted=False, reasons=("bad marker",)),
    )
    with pytest.raises(ValueError, match="quality-accepted"):
        build_rew_impulse_response(rejected, protocol)
