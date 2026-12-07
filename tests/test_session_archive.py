import json
import zipfile

import numpy as np
import pytest

from awave_phasealign.level_calibration import LevelCalibrationResult, LevelProbeReport
from awave_phasealign.quality import (
    FrequencyBandSnr, FrequencyDependentSnrReport, SweepSnrReport,
)
from awave_phasealign.session import MeasurementSession
from awave_phasealign.rew_ir_exchange import RewImpulseResponse
from awave_phasealign.session_archive import (
    SessionArchiveError, load_measurement_session, save_measurement_session,
)
from awave_phasealign.signal_protocol import (
    CaptureAnalysis, ComplexFrequencyResponse, QualityReport,
)
from awave_phasealign.workflow import MeasurementState


def _analysis():
    frequencies = np.linspace(100.0, 1000.0, 32)
    transfer = np.exp(1j * np.linspace(0.0, 0.2, len(frequencies)))
    frf = ComplexFrequencyResponse(
        frequencies_hz=frequencies,
        transfer=transfer,
        magnitude_db=20.0 * np.log10(np.abs(transfer)),
        phase_deg=np.rad2deg(np.angle(transfer)),
        time_origin_samples=0.0,
        valid_bins=np.ones(len(frequencies), dtype=bool),
    )
    return CaptureAnalysis(
        clock_estimate=None,
        quality_report=QualityReport(
            accepted=True, reasons=(), clipping_fraction=0.0,
            marker_1_peak=0.9, marker_2_peak=0.9, drift_ppm=0.0,
        ),
        corrected_recording=None, sweep_start_sample=None,
        deconvolution=None, frf=frf,
        broadband_snr_report=SweepSnrReport(
            snr_db=30.0, signal_rms=0.1, noise_rms=0.001,
            signal_sample_count=1000, noise_sample_count=500,
            accepted=True, reasons=(),
        ),
        frequency_snr_report=FrequencyDependentSnrReport(
            bands=(FrequencyBandSnr(
                100.0, 1000.0, 30.0, 1.0, 0.001, True, None, 0.0,
            ),),
            accepted=True, min_snr_db=15.0, reasons=(),
        ),
    )


def _session():
    session = MeasurementSession(
        "front_left", context_fingerprint="capture-context-v1",
        required_repeats=3,
    )
    session.routing_prepared()
    session.confirm_routing()
    calibration = LevelCalibrationResult(
        accepted=True, selected_level_dbfs=-36.0,
        reports=(LevelProbeReport(
            playback_level_dbfs=-36.0, captured_peak_dbfs=-18.0,
            signal_rms_dbfs=-24.0, noise_rms_dbfs=-60.0,
            snr_db=36.0, clipping_fraction=0.0, stable=True,
        ),),
        reasons=(), context_fingerprint="capture-context-v1",
    )
    session.level_calibration_finished(calibration)
    for index in range(3):
        if index:
            session.start_repeat_measurement()
        assert session.record_capture(_analysis(), context_fingerprint="capture-context-v1")
    assert session.assess_series().accepted
    assert session.state is MeasurementState.RECOMMENDATION
    return session


def test_session_archive_round_trip_preserves_frf_workflow_and_quality_metrics(tmp_path):
    from awave_phasealign.microphone_calibration import parse_microphone_calibration
    original = _session()
    calibration = parse_microphone_calibration(
        "# orientation_deg=90\n20,0\n100,1\n1000,2",
        source_name="em01_90.txt", orientation_deg=90,
    )
    original._microphone_calibration_identity = {
        "fingerprint": calibration.fingerprint,
        "orientation_deg": calibration.orientation_deg,
        "source_sha256": calibration.source_sha256,
        "source_name": calibration.source_name,
    }
    archive = tmp_path / "front-left.awavesq"
    assert save_measurement_session(original, archive) == archive

    restored = load_measurement_session(archive)
    assert restored.speaker_id == original.speaker_id
    assert restored.context_fingerprint == original.context_fingerprint
    assert restored.microphone_calibration_provenance == original.microphone_calibration_provenance
    assert restored.microphone_calibration_fingerprint == original.microphone_calibration_fingerprint
    assert restored.state is MeasurementState.RECOMMENDATION
    assert restored.completed_repeats == 3
    assert restored.level_calibration == original.level_calibration
    assert restored.repeatability_result.accepted
    assert restored.repeatability_result.report.measurement_count == 3
    assert len(restored.arrival_times_ms) == 3
    assert len(restored.capture_quality_history) == 3
    assert restored.capture_quality_history[0].accepted
    assert restored.capture_quality_history[0].broadband_snr_report.snr_db == 30.0
    assert restored.capture_quality_history[0].quality_gate_status == "accepted"
    assert restored.capture_quality_history[0].quality_gate_blockers == ()
    assert restored.capture_quality_history[0].quality_gate_warnings == ()
    for actual, expected in zip(restored.responses, original.responses):
        np.testing.assert_array_equal(actual.frequencies_hz, expected.frequencies_hz)
        np.testing.assert_array_equal(actual.transfer, expected.transfer)
        np.testing.assert_array_equal(actual.valid_bins, expected.valid_bins)


def test_session_archive_rejects_mismatched_current_context(tmp_path):
    archive = tmp_path / "session.awavesq"
    save_measurement_session(_session(), archive)
    with pytest.raises(SessionArchiveError, match="context differs"):
        load_measurement_session(
            archive, expected_context_fingerprint="different-context",
        )


def test_session_archive_rejects_changed_dsp_fingerprint(tmp_path):
    from awave_phasealign.summation_context import SummationMeasurementContext, frequency_grid_fingerprint

    session = _session()
    frequencies = session.responses[0].frequencies_hz
    context = SummationMeasurementContext(
        system_context_fingerprint="system-v1",
        microphone_position_fingerprint="mic-v1",
        reference_path_fingerprint="right-cdt-v1",
        timebase_reference_fingerprint="dual-marker-v1",
        dsp_state_fingerprint="dsp-v1",
        playback_level_reference_fingerprint="fixed-level-v1",
        playback_level_dbfs=-36.0,
        signal_chain_fingerprint="chain-v1",
        frequency_grid_fingerprint=frequency_grid_fingerprint(frequencies),
    )
    # Rebuild with the context bound at session creation; do not mutate a session's invariants.
    bound = MeasurementSession(
        "front_left", context_fingerprint="capture-context-v1",
        summation_context=context,
    )
    archive = tmp_path / "dsp-bound.awavesq"
    save_measurement_session(bound, archive)
    with pytest.raises(SessionArchiveError, match="different DSP state"):
        load_measurement_session(archive, expected_dsp_state_fingerprint="dsp-v2")


def test_session_archive_rejects_array_checksum_mismatch(tmp_path):
    archive = tmp_path / "session.awavesq"
    save_measurement_session(_session(), archive)
    damaged = tmp_path / "damaged.awavesq"
    with zipfile.ZipFile(archive, "r") as source:
        manifest = source.read("manifest.json")
        arrays = bytearray(source.read("arrays.npz"))
    arrays[-1] ^= 0x01
    with zipfile.ZipFile(damaged, "w", compression=zipfile.ZIP_DEFLATED) as target:
        target.writestr("manifest.json", manifest)
        target.writestr("arrays.npz", arrays)
    with pytest.raises(SessionArchiveError, match="checksum"):
        load_measurement_session(damaged)


def test_session_archive_rejects_unknown_version(tmp_path):
    archive = tmp_path / "session.awavesq"
    save_measurement_session(_session(), archive)
    unsupported = tmp_path / "future.awavesq"
    with zipfile.ZipFile(archive, "r") as source:
        manifest = json.loads(source.read("manifest.json"))
        arrays = source.read("arrays.npz")
    manifest["version"] = 999
    with zipfile.ZipFile(unsupported, "w", compression=zipfile.ZIP_DEFLATED) as target:
        target.writestr("manifest.json", json.dumps(manifest))
        target.writestr("arrays.npz", arrays)
    with pytest.raises(SessionArchiveError, match="unsupported measurement session version"):
        load_measurement_session(unsupported)



def test_session_archive_preserves_rejected_capture_diagnostics_without_consuming_repeat(tmp_path):
    from dataclasses import replace

    session = MeasurementSession("front_left", context_fingerprint="capture-context-v1")
    session.routing_prepared()
    session.confirm_routing()
    calibration = LevelCalibrationResult(
        accepted=True, selected_level_dbfs=-36.0,
        reports=(LevelProbeReport(
            playback_level_dbfs=-36.0, captured_peak_dbfs=-18.0,
            signal_rms_dbfs=-24.0, noise_rms_dbfs=-60.0,
            snr_db=36.0, clipping_fraction=0.0, stable=True,
        ),),
        reasons=(), context_fingerprint="capture-context-v1",
    )
    session.level_calibration_finished(calibration)
    base_analysis = _analysis()
    failed = replace(
        base_analysis,
        quality_report=QualityReport(
            accepted=False, reasons=("clipping",), clipping_fraction=0.1,
            marker_1_peak=0.9, marker_2_peak=0.9, drift_ppm=0.0,
        ),
        broadband_snr_report=replace(
            base_analysis.broadband_snr_report,
            accepted=False, reasons=("broadband SNR below preferred threshold",),
        ),
    )
    assert not session.record_capture(failed, context_fingerprint="capture-context-v1")
    archive = tmp_path / "rejected.awavesq"
    save_measurement_session(session, archive)

    restored = load_measurement_session(archive)
    assert restored.state is MeasurementState.RETRY
    assert restored.completed_repeats == 0
    assert restored.responses == ()
    assert len(restored.capture_quality_history) == 1
    snapshot = restored.capture_quality_history[0]
    assert not snapshot.accepted
    assert snapshot.quality_report.reasons == ("clipping",)
    assert snapshot.quality_gate_status == "rejected"
    assert "clipping" in snapshot.quality_gate_blockers
    assert snapshot.quality_gate_warnings



def test_legacy_archive_migrates_capture_quality_snapshot_fields(tmp_path):
    archive = tmp_path / "current.awavesq"
    legacy = tmp_path / "legacy.awavesq"
    save_measurement_session(_session(), archive)
    with zipfile.ZipFile(archive, "r") as source:
        manifest = json.loads(source.read("manifest.json"))
        arrays = source.read("arrays.npz")

    snapshots = manifest["session"]["capture_quality_history"]["$tuple"]
    for snapshot in snapshots:
        fields = snapshot["fields"]
        fields.pop("quality_gate_status")
        fields.pop("quality_gate_blockers")
        fields.pop("quality_gate_warnings")

    with zipfile.ZipFile(legacy, "w", compression=zipfile.ZIP_DEFLATED) as target:
        target.writestr("manifest.json", json.dumps(manifest))
        target.writestr("arrays.npz", arrays)

    restored = load_measurement_session(legacy)
    assert len(restored.capture_quality_history) == 3
    for snapshot in restored.capture_quality_history:
        assert snapshot.quality_gate_status == "accepted"
        assert snapshot.quality_gate_blockers == ()
        assert snapshot.quality_gate_warnings == ()


def test_archive_rejects_partial_legacy_quality_gate_schema(tmp_path):
    archive = tmp_path / "current.awavesq"
    malformed = tmp_path / "malformed.awavesq"
    save_measurement_session(_session(), archive)
    with zipfile.ZipFile(archive, "r") as source:
        manifest = json.loads(source.read("manifest.json"))
        arrays = source.read("arrays.npz")
    snapshot = manifest["session"]["capture_quality_history"]["$tuple"][0]["fields"]
    snapshot.pop("quality_gate_warnings")
    with zipfile.ZipFile(malformed, "w", compression=zipfile.ZIP_DEFLATED) as target:
        target.writestr("manifest.json", json.dumps(manifest))
        target.writestr("arrays.npz", arrays)
    with pytest.raises(SessionArchiveError, match="invalid fields for CaptureQualitySnapshot"):
        load_measurement_session(malformed)



def test_session_archive_round_trip_preserves_timing_qualified_ir(tmp_path):
    original = _session()
    ir = np.zeros(256, dtype=np.float64)
    ir[32] = 0.75
    capture = RewImpulseResponse(
        impulse_response=ir,
        sample_rate_hz=48_000,
        ir_start_sample=99_987.75,
        source_ir_start_sample=100_000.0,
        expected_linear_peak_sample=103_600.0,
        detected_peak_sample=103_612.25,
        sweep_start_sample=20_000.0,
        marker_1_sample=12_000.5,
        marker_2_sample=450_000.75,
        marker_1_peak=0.91,
        marker_2_peak=0.89,
        clock_ratio=1.00001,
        drift_ppm=10.0,
        capture_sample_rate_hz=48_000,
        nominal_capture_to_playback_ratio=1.0,
        protocol_sweep_start_sample=20_000,
        protocol_sweep_length_samples=83_601,
        protocol_marker_1_sample=12_000,
        protocol_marker_2_sample=450_000,
        protocol_marker_length_samples=1_200,
        sweep_start_hz=20.0,
        sweep_end_hz=20_000.0,
        sweep_channel="left",
        protocol_sha256="a" * 64,
    )
    original._impulse_responses = [capture, capture, capture]
    archive = tmp_path / "session-with-ir.awavesq"
    save_measurement_session(original, archive)

    restored = load_measurement_session(archive)
    assert len(restored.impulse_responses) == 3
    for actual in restored.impulse_responses:
        assert actual is not None
        np.testing.assert_array_equal(actual.impulse_response, capture.impulse_response)
        assert actual.detected_peak_sample == capture.detected_peak_sample
        assert actual.marker_1_sample == capture.marker_1_sample
        assert actual.marker_2_sample == capture.marker_2_sample
        assert actual.protocol_sha256 == capture.protocol_sha256


def test_session_archive_round_trip_and_migrate_microphone_position_tolerance(tmp_path):
    from awave_phasealign.summation_context import SummationMeasurementContext

    context = SummationMeasurementContext(
        system_context_fingerprint="system-v1",
        microphone_position_fingerprint="seat-landmark-v1",
        reference_path_fingerprint="right-cdt-v1",
        timebase_reference_fingerprint="dual-marker-v1",
        dsp_state_fingerprint="dsp-v1",
        playback_level_reference_fingerprint="fixed-level-v1",
        playback_level_dbfs=-36.0,
        signal_chain_fingerprint="chain-v1",
        frequency_grid_fingerprint="grid-v1",
        microphone_position_offset_mm=(2.0, -1.0, 0.5),
        microphone_position_orientation_deg=(0.0, 1.0, -1.0),
    )
    session = MeasurementSession("front_left", context_fingerprint="position-v1", summation_context=context)
    archive = tmp_path / "position.awavesq"
    save_measurement_session(session, archive)
    restored = load_measurement_session(archive)
    assert restored.summation_context.microphone_position_offset_mm == (2.0, -1.0, 0.5)
    assert restored.summation_context.microphone_position_orientation_deg == (0.0, 1.0, -1.0)

    legacy = tmp_path / "position-legacy.awavesq"
    with zipfile.ZipFile(archive, "r") as source:
        manifest = json.loads(source.read("manifest.json"))
        arrays = source.read("arrays.npz")
    fields = manifest["session"]["summation_context"]["fields"]
    fields.pop("microphone_position_offset_mm")
    fields.pop("microphone_position_orientation_deg")
    with zipfile.ZipFile(legacy, "w", compression=zipfile.ZIP_DEFLATED) as target:
        target.writestr("manifest.json", json.dumps(manifest))
        target.writestr("arrays.npz", arrays)
    migrated = load_measurement_session(legacy)
    assert migrated.summation_context.microphone_position_offset_mm is None
    assert migrated.summation_context.microphone_position_orientation_deg is None
