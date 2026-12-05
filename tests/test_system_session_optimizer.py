import numpy as np
import pytest

from awave_phasealign.global_optimizer import A10D_EMITTER_CHANNEL_GROUPS
from awave_phasealign.crossover_config import (
    AcousticCrossoverBranch, EmitterAcousticCrossover, acoustic_crossover_fingerprint,
)
from awave_phasealign.level_calibration import LevelCalibrationResult, LevelProbeReport
from awave_phasealign.quality import FrequencyBandSnr, FrequencyDependentSnrReport, SweepSnrReport
from awave_phasealign.session import MeasurementSession
from awave_phasealign.signal_protocol import (
    CaptureAnalysis, ComplexFrequencyResponse, QualityReport,
)
from awave_phasealign.system_session_optimizer import optimize_measured_system
from awave_phasealign.workflow import MeasurementState


def _acoustic_crossovers():
    return [
        EmitterAcousticCrossover(
            channel_group=group,
            hpf=AcousticCrossoverBranch(False),
            lpf=AcousticCrossoverBranch(False),
        )
        for group in A10D_EMITTER_CHANNEL_GROUPS
    ]


def _analysis(frequencies, phase_deg=0.0, valid=None):
    f = np.asarray(frequencies, dtype=np.float64)
    valid_bins = np.ones(len(f), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    transfer = np.exp(1j * np.deg2rad(phase_deg)) * np.ones(len(f), dtype=np.complex128)
    transfer = transfer.copy()
    transfer[~valid_bins] = np.nan + 1j * np.nan
    frf = ComplexFrequencyResponse(
        frequencies_hz=f.copy(), transfer=transfer,
        magnitude_db=np.where(valid_bins, 0.0, np.nan),
        phase_deg=np.where(valid_bins, phase_deg, np.nan),
        time_origin_samples=0.0, valid_bins=valid_bins.copy(),
    )
    band = FrequencyBandSnr(
        float(f[0]), float(f[-1] + 1.0), 30.0, 1.0, 0.001,
        True, None, 0.0,
    )
    return CaptureAnalysis(
        clock_estimate=None,
        quality_report=QualityReport(True, (), 0.0, 0.9, 0.9, 0.0),
        corrected_recording=None, sweep_start_sample=None,
        deconvolution=None, frf=frf,
        broadband_snr_report=SweepSnrReport(
            30.0, 0.1, 0.001, 1000, 500, True, (),
        ),
        frequency_snr_report=FrequencyDependentSnrReport(
            (band,), True, 15.0, (),
        ),
    )


def _accepted_session(
    speaker_id, frequencies, phase_deg=0.0, repeats=3, channel_group=None,
    phase_by_repeat=None, valid_by_repeat=None,
):
    session = MeasurementSession(
        speaker_id, context_fingerprint=f"emitter-route-{speaker_id}",
        system_context_fingerprint="shared-vehicle-mic-reference-dsp-v1",
        channel_group=channel_group,
        acoustic_crossover_fingerprint=acoustic_crossover_fingerprint(_acoustic_crossovers()),
        required_repeats=repeats,
    )
    session.routing_prepared()
    session.confirm_routing()
    probe = LevelProbeReport(
        playback_level_dbfs=-36.0, captured_peak_dbfs=-18.0,
        signal_rms_dbfs=-24.0, noise_rms_dbfs=-60.0, snr_db=36.0,
        clipping_fraction=0.0, stable=True,
    )
    session.level_calibration_finished(LevelCalibrationResult(
        accepted=True, selected_level_dbfs=-36.0, reports=(probe,),
        reasons=(), context_fingerprint=f"emitter-route-{speaker_id}",
    ))
    if phase_by_repeat is not None and len(phase_by_repeat) != repeats:
        raise ValueError("phase_by_repeat length must match repeats")
    if valid_by_repeat is not None and len(valid_by_repeat) != repeats:
        raise ValueError("valid_by_repeat length must match repeats")
    for index in range(repeats):
        if index:
            session.start_repeat_measurement()
        current_phase = phase_deg if phase_by_repeat is None else phase_by_repeat[index]
        current_valid = None if valid_by_repeat is None else valid_by_repeat[index]
        assert session.record_capture(
            _analysis(frequencies, current_phase, valid=current_valid),
            context_fingerprint=f"emitter-route-{speaker_id}",
        )
    result = session.assess_series()
    assert result.accepted
    assert session.state is MeasurementState.RECOMMENDATION
    return session


def _seven_sessions(frequencies):
    return [
        _accepted_session(
            f"emitter_{index}", frequencies, phase_deg=index * 3,
            channel_group=A10D_EMITTER_CHANNEL_GROUPS[index],
        )
        for index in range(7)
    ]


def test_system_optimizer_consumes_only_repeatability_accepted_sessions():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    masks = np.ones((7, len(frequencies)), dtype=bool)

    result = optimize_measured_system(
        sessions, active_masks=masks, acoustic_crossovers=_acoustic_crossovers(),
        delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
    )

    assert len(result.emitters) == 7
    assert result.emitters[1].is_reference
    assert result.reference_channel_group == (2,)
    assert all(item.optimized for index, item in enumerate(result.emitters) if index != 1)
    assert result.phase_model_verified is False
    assert result.coherence_was_supplied is False


def test_system_optimizer_rejects_session_before_repeatability_gate():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    incomplete = MeasurementSession(
        "not_ready", context_fingerprint="emitter-route-not_ready",
        system_context_fingerprint="shared-vehicle-mic-reference-dsp-v1",
        channel_group=A10D_EMITTER_CHANNEL_GROUPS[4],
    )
    sessions[4] = incomplete
    masks = np.ones((7, len(frequencies)), dtype=bool)

    with pytest.raises(RuntimeError, match="has not passed repeatability"):
        optimize_measured_system(
            sessions, active_masks=masks, acoustic_crossovers=_acoustic_crossovers(),
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_intersects_passbands_with_validity_of_every_repeat():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    masks = np.ones((7, len(frequencies)), dtype=bool)
    # This mask deliberately leaves only two bins for emitter 0.
    masks[0] = False
    masks[0, :2] = True

    with pytest.raises(ValueError, match="at least three usable bins"):
        optimize_measured_system(
            sessions, active_masks=masks, acoustic_crossovers=_acoustic_crossovers(),
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_rejects_frequency_grid_mismatch_across_emitters():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    other = np.linspace(101.0, 1001.0, 32)
    sessions[6] = _accepted_session(
        "subwoofer_7_8", other, channel_group=A10D_EMITTER_CHANNEL_GROUPS[6]
    )
    masks = np.ones((7, len(frequencies)), dtype=bool)

    with pytest.raises(ValueError, match="incompatible frequency grid"):
        optimize_measured_system(
            sessions, active_masks=masks, acoustic_crossovers=_acoustic_crossovers(),
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_rejects_sessions_with_different_shared_system_contexts():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    other = MeasurementSession(
        "different_vehicle_context", context_fingerprint="different-route",
        system_context_fingerprint="different-mic-position-or-dsp-state",
        channel_group=A10D_EMITTER_CHANNEL_GROUPS[3],
    )
    sessions[3] = other
    masks = np.ones((7, len(frequencies)), dtype=bool)

    with pytest.raises(ValueError, match="same non-empty system_context_fingerprint"):
        optimize_measured_system(
            sessions, active_masks=masks, acoustic_crossovers=_acoustic_crossovers(),
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_rejects_reused_capture_context_for_two_emitters():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    sessions[6] = _accepted_session(
        "emitter_0", frequencies, channel_group=A10D_EMITTER_CHANNEL_GROUPS[6]
    )
    masks = np.ones((7, len(frequencies)), dtype=bool)

    with pytest.raises(ValueError, match="distinct capture context fingerprint"):
        optimize_measured_system(
            sessions, active_masks=masks, acoustic_crossovers=_acoustic_crossovers(),
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_rejects_sessions_passed_in_wrong_physical_channel_order():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    sessions[0], sessions[1] = sessions[1], sessions[0]
    masks = np.ones((7, len(frequencies)), dtype=bool)

    with pytest.raises(ValueError, match="exact order"):
        optimize_measured_system(
            sessions, active_masks=masks, acoustic_crossovers=_acoustic_crossovers(),
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_measurement_session_rejects_boolean_as_physical_channel_number():
    with pytest.raises(ValueError, match="channel_group"):
        MeasurementSession(
            "invalid_channel", context_fingerprint="route-invalid",
            channel_group=(True,),
        )


def test_system_optimizer_rejects_missing_shared_system_context():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    sessions[2] = MeasurementSession(
        "missing_system_context", context_fingerprint="emitter-route-missing",
        channel_group=A10D_EMITTER_CHANNEL_GROUPS[2],
    )
    masks = np.ones((7, len(frequencies)), dtype=bool)

    with pytest.raises(ValueError, match="same non-empty system_context_fingerprint"):
        optimize_measured_system(
            sessions, active_masks=masks, acoustic_crossovers=_acoustic_crossovers(),
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_averages_repeats_and_intersects_every_validity_mask(monkeypatch):
    import awave_phasealign.system_session_optimizer as integration

    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    valid = np.ones(len(frequencies), dtype=bool)
    valid[5:11] = False
    sessions[0] = _accepted_session(
        "emitter_0", frequencies,
        channel_group=A10D_EMITTER_CHANNEL_GROUPS[0],
        phase_by_repeat=(0.0, 2.0, 4.0),
        valid_by_repeat=(valid, np.ones(len(frequencies), dtype=bool),
                         np.ones(len(frequencies), dtype=bool)),
    )
    captured = {}

    def fake_optimizer(frequency_hz, responses, *, active_masks,
                       delay_candidates_ms, allow_polarity_inversion=True,
                       max_iterations=20):
        captured["frequency_hz"] = frequency_hz.copy()
        captured["responses"] = responses.copy()
        captured["active_masks"] = active_masks.copy()
        return "captured"

    monkeypatch.setattr(integration, "optimize_system_alignment", fake_optimizer)
    masks = np.ones((7, len(frequencies)), dtype=bool)
    result = integration.optimize_measured_system(
        sessions, active_masks=masks, acoustic_crossovers=_acoustic_crossovers(),
        delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
    )

    expected_mean = np.mean(np.exp(1j * np.deg2rad([0.0, 2.0, 4.0])))
    assert result == "captured"
    assert np.count_nonzero(captured["active_masks"][0]) == len(frequencies) - 6
    np.testing.assert_allclose(
        captured["responses"][0, captured["active_masks"][0]],
        expected_mean, rtol=0.0, atol=1e-12,
    )
    assert np.all(captured["responses"][0, ~captured["active_masks"][0]] == 0.0)


def test_system_optimizer_rejects_stale_measurements_after_acoustic_crossover_change():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    changed = _acoustic_crossovers()
    changed[0] = EmitterAcousticCrossover(
        channel_group=A10D_EMITTER_CHANNEL_GROUPS[0],
        hpf=AcousticCrossoverBranch(True, 400.0, "unknown", None),
        lpf=AcousticCrossoverBranch(False),
    )
    masks = np.ones((7, len(frequencies)), dtype=bool)

    with pytest.raises(ValueError, match="fingerprint is missing or stale"):
        optimize_measured_system(
            sessions, active_masks=masks, acoustic_crossovers=changed,
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )
