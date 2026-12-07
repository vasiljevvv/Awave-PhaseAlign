from dataclasses import replace
import numpy as np
import pytest

from awave_phasealign.acoustic_crossover import AcousticCrossoverConfig, AcousticFilter
from awave_phasealign.global_optimizer import A10D_EMITTER_CHANNEL_GROUPS, SystemAlignmentResult
from awave_phasealign.a10d_dsp_state import A10DDSPState, A10DEmitterDSPState
from awave_phasealign.rigid_group_delay import RigidGroupDelayResult
from awave_phasealign.level_calibration import LevelCalibrationResult, LevelProbeReport
from awave_phasealign.quality import FrequencyBandSnr, FrequencyDependentSnrReport, SweepSnrReport
from awave_phasealign.session import LinearityCaptureEvidence, MeasurementSession
from awave_phasealign.summation_context import SummationMeasurementContext, frequency_grid_fingerprint
from awave_phasealign.signal_protocol import (
    CaptureAnalysis, ComplexFrequencyResponse, QualityReport,
)
from awave_phasealign import system_session_optimizer as system_optimizer_module
from awave_phasealign.system_session_optimizer import optimize_measured_system
from awave_phasealign.workflow import MeasurementState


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



def _summation_context(frequencies, **changes):
    values = dict(
        system_context_fingerprint="shared-vehicle-mic-reference-dsp-v1",
        microphone_position_fingerprint="mic-seat-fixed-v1",
        reference_path_fingerprint="right-cdt-reference-v1",
        timebase_reference_fingerprint="dual-marker-drift-corrected-v1",
        dsp_state_fingerprint="dsp-state-after-manual-entry-v1",
        playback_level_reference_fingerprint="fixed-level-calibration-v1",
        playback_level_dbfs=-36.0,
        signal_chain_fingerprint="usb-mic-and-playback-chain-v1",
        frequency_grid_fingerprint=frequency_grid_fingerprint(frequencies),
    )
    values.update(changes)
    return SummationMeasurementContext(**values)


def _accepted_session(
    speaker_id, frequencies, phase_deg=0.0, repeats=3, channel_group=None,
    phase_by_repeat=None, valid_by_repeat=None,
    acoustic_crossover=AcousticCrossoverConfig(), summation_context=None,
    sweep_level_dbfs=None,
):
    shared_context = (
        _summation_context(frequencies)
        if summation_context is None else summation_context
    )
    level_dbfs = (shared_context.playback_level_dbfs
                  if sweep_level_dbfs is None else sweep_level_dbfs)
    session = MeasurementSession(
        speaker_id, context_fingerprint=f"emitter-route-{speaker_id}",
        system_context_fingerprint=shared_context.system_context_fingerprint,
        summation_context=shared_context,
        channel_group=channel_group,
        acoustic_crossover=acoustic_crossover,
        required_repeats=repeats,
    )
    session.routing_prepared()
    session.confirm_routing()
    probe = LevelProbeReport(
        playback_level_dbfs=level_dbfs, captured_peak_dbfs=-18.0,
        signal_rms_dbfs=-24.0, noise_rms_dbfs=-60.0, snr_db=36.0,
        clipping_fraction=0.0, stable=True,
    )
    session.level_calibration_finished(LevelCalibrationResult(
        accepted=True, selected_level_dbfs=level_dbfs, reports=(probe,),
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
    linearity = session.assess_linearity(
        tuple(LinearityCaptureEvidence(
            frf=response, playback_level_dbfs=-42.0,
            context_fingerprint=f"emitter-route-{speaker_id}",
            reference_path_fingerprint=shared_context.reference_path_fingerprint,
            sweep_channel="left",
        ) for response in session.responses[:2]),
        tuple(LinearityCaptureEvidence(
            frf=response, playback_level_dbfs=-30.0,
            context_fingerprint=f"emitter-route-{speaker_id}",
            reference_path_fingerprint=shared_context.reference_path_fingerprint,
            sweep_channel="left",
        ) for response in session.responses[:2]),
        low_level_calibration=LevelCalibrationResult(
            accepted=True, selected_level_dbfs=-42.0,
            reports=(replace(probe, playback_level_dbfs=-42.0),),
            reasons=(), context_fingerprint=f"emitter-route-{speaker_id}",
        ),
        high_level_calibration=LevelCalibrationResult(
            accepted=True, selected_level_dbfs=-30.0,
            reports=(replace(probe, playback_level_dbfs=-30.0),),
            reasons=(), context_fingerprint=f"emitter-route-{speaker_id}",
        ),
        low_level_dbfs=-42.0, high_level_dbfs=-30.0,
        minimum_level_separation_db=6.0,
        context_fingerprint=f"emitter-route-{speaker_id}",
        reference_path_fingerprint=shared_context.reference_path_fingerprint,
        threshold_basis="Synthetic optimizer-fixture limits; not production calibration",
        threshold_basis_fingerprint="synthetic-fixture-basis-v1",
        max_magnitude_delta_db=0.5, max_phase_delta_deg=5.0,
        repeatability_min_relative_magnitude_db=-40.0,
        repeatability_max_magnitude_std_p95_db=1.0,
        repeatability_max_phase_std_p95_deg=15.0,
        repeatability_max_phase_std_max_deg=45.0,
        repeatability_min_phase_consistency_p05=0.95,
    )
    assert linearity.accepted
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

    result = optimize_measured_system(
        sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
    )

    assert len(result.emitters) == 7
    assert result.emitters[1].is_reference
    assert result.reference_channel_group == (2,)
    assert [item.optimized for item in result.emitters] == [
        True, False, True, True, False, False, True,
    ]
    assert result.emitters[4].optimized is False  # rear left, output 5
    assert result.emitters[5].optimized is False  # rear right, output 6
    assert result.emitters[6].optimized is True   # subwoofer, outputs 7-8
    assert result.alignment_scope == "front_stage"
    assert result.phase_model_verified is False
    assert result.coherence_was_supplied is False
    assert result.phase_repeatability_was_supplied is True
    assert result.source_dsp_state_fingerprint == sessions[0].summation_context.dsp_state_fingerprint


def test_system_optimizer_averages_extreme_finite_complex_frfs_without_overflow():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    extreme = np.full(len(frequencies), 1e308 + 1e308j, dtype=np.complex128)
    for session in sessions:
        session._series.responses[:] = [
            replace(response, transfer=extreme.copy())
            for response in session._series.responses
        ]

    result = optimize_measured_system(
        sessions, delay_candidates_ms=np.array([0.0]),
    )

    assert np.isfinite(result.score)
    assert result.score == pytest.approx(1.0, abs=1e-12)


def test_system_optimizer_intersects_capture_validity_with_repeatability_mask(monkeypatch):
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    session = sessions[0]
    report = session.repeatability_result.report
    repeatability_mask = report.valid_bins.copy()
    repeatability_mask[12:16] = False
    phase_consistency = report.phase_consistency.copy()
    phase_consistency[:12] = 0.97
    phase_consistency[16:] = 0.99
    session._repeatability_result = replace(
        session.repeatability_result,
        report=replace(
            report,
            valid_bins=repeatability_mask,
            phase_consistency=phase_consistency,
        ),
    )

    original_optimizer = system_optimizer_module.optimize_system_alignment
    captured = {}

    def capture_active_masks(*args, **kwargs):
        captured["active_masks"] = kwargs["active_masks"].copy()
        captured["phase_repeatability"] = kwargs["phase_repeatability"].copy()
        return original_optimizer(*args, **kwargs)

    monkeypatch.setattr(
        system_optimizer_module, "optimize_system_alignment", capture_active_masks,
    )
    optimize_measured_system(
        sessions, delay_candidates_ms=np.array([0.0]),
    )

    # The repeatability report's null/instability exclusions must reach the
    # actual phase optimizer, not merely remain diagnostic metadata.
    assert not captured["active_masks"][0, 12:16].any()
    assert captured["active_masks"][0, :12].all()
    assert captured["active_masks"][0, 16:].all()
    assert not captured["phase_repeatability"][0, 12:16].any()
    assert captured["phase_repeatability"][0, :12].min() == pytest.approx(0.97)
    assert captured["phase_repeatability"][0, 16:].min() == pytest.approx(0.99)


def test_system_optimizer_rejects_stale_repeatability_frequency_grid():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    session = sessions[0]
    report = session.repeatability_result.report
    wrong_grid = report.frequencies_hz.copy()
    wrong_grid[10] += 0.1
    session._repeatability_result = replace(
        session.repeatability_result,
        report=replace(report, frequencies_hz=wrong_grid),
    )

    with pytest.raises(ValueError, match="repeatability report uses an incompatible frequency grid"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([0.0]),
        )


def test_system_optimizer_rejects_session_before_repeatability_gate():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    incomplete = MeasurementSession(
        "not_ready", context_fingerprint="emitter-route-not_ready",
        system_context_fingerprint="shared-vehicle-mic-reference-dsp-v1",
        summation_context=_summation_context(frequencies),
        channel_group=A10D_EMITTER_CHANNEL_GROUPS[4],
    )
    sessions[4] = incomplete

    with pytest.raises(RuntimeError, match="has not passed repeatability"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_rejects_nonfinite_or_nonmonotonic_frequency_grid_at_boundary():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    invalid_grid = frequencies.copy()
    invalid_grid[10] = np.nan
    sessions[0]._series.responses[0] = replace(
        sessions[0].responses[0], frequencies_hz=invalid_grid,
    )
    with pytest.raises(ValueError, match="finite, positive, strictly increasing"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_rejects_nonincreasing_frequency_grid_at_boundary():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    invalid_grid = frequencies.copy()
    invalid_grid[10] = invalid_grid[9]
    sessions[0]._series.responses[0] = replace(
        sessions[0].responses[0], frequencies_hz=invalid_grid,
    )
    with pytest.raises(ValueError, match="finite, positive, strictly increasing"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_rejects_malformed_transfer_and_validity_arrays():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    original = sessions[0].responses[0]
    sessions[0]._series.responses[0] = replace(
        original, transfer=np.ones(len(frequencies) - 1, dtype=np.complex128),
    )
    with pytest.raises(ValueError, match="invalid transfer array shape"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )
    sessions = _seven_sessions(frequencies)
    original = sessions[0].responses[0]
    sessions[0]._series.responses[0] = replace(
        original, valid_bins=np.ones(len(frequencies) - 1, dtype=bool),
    )
    with pytest.raises(ValueError, match="invalid valid_bins array"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_rejects_frequency_grid_mismatch_across_emitters():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    other = np.linspace(101.0, 1001.0, 32)
    sessions[6] = _accepted_session(
        "subwoofer_7_8", other, channel_group=A10D_EMITTER_CHANNEL_GROUPS[6]
    )

    with pytest.raises(ValueError, match="summation measurement context; frequency_grid_fingerprint differs"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_rejects_frequency_grid_mismatch_between_repeats_of_same_emitter():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    shifted_grid = np.linspace(100.1, 1000.1, 32)
    original = sessions[0].responses[1]
    sessions[0]._series.responses[1] = replace(
        original, frequencies_hz=shifted_grid,
    )

    with pytest.raises(
        ValueError, match="session 0 repeat 1 uses an incompatible frequency grid"
    ):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_rejects_sessions_with_different_shared_system_contexts():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    other = MeasurementSession(
        "different_vehicle_context", context_fingerprint="different-route",
        system_context_fingerprint=None,
        summation_context=_summation_context(frequencies, system_context_fingerprint="different-mic-position-or-dsp-state"),
        channel_group=A10D_EMITTER_CHANNEL_GROUPS[3],
    )
    sessions[3] = other

    with pytest.raises(ValueError, match="summation measurement context; system_context_fingerprint differs"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_rejects_reused_capture_context_for_two_emitters():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    sessions[6] = _accepted_session(
        "emitter_0", frequencies, channel_group=A10D_EMITTER_CHANNEL_GROUPS[6]
    )

    with pytest.raises(ValueError, match="distinct capture context fingerprint"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_rejects_sessions_passed_in_wrong_physical_channel_order():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    sessions[0], sessions[1] = sessions[1], sessions[0]

    with pytest.raises(ValueError, match="exact order"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_measurement_session_rejects_boolean_as_physical_channel_number():
    with pytest.raises(ValueError, match="channel_group"):
        MeasurementSession(
            "invalid_channel", context_fingerprint="route-invalid",
            channel_group=(True,),
        )


def test_system_optimizer_does_not_require_legacy_fingerprint_when_full_context_exists():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    sessions[2]._system_context_fingerprint = None

    result = optimize_measured_system(
        sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
    )
    assert len(result.emitters) == 7


def test_system_optimizer_rejects_session_without_full_context():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    sessions[2] = MeasurementSession(
        "missing_full_context", context_fingerprint="emitter-route-missing",
        system_context_fingerprint="shared-vehicle-mic-reference-dsp-v1",
        channel_group=A10D_EMITTER_CHANNEL_GROUPS[2],
    )

    with pytest.raises(ValueError, match="complete SummationMeasurementContext"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_system_optimizer_averages_repeats_and_intersects_validity_masks(monkeypatch):
    import awave_phasealign.system_session_optimizer as integration

    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    valid = np.ones(len(frequencies), dtype=bool)
    valid[25:31] = False
    sessions[0] = _accepted_session(
        "emitter_0", frequencies,
        channel_group=A10D_EMITTER_CHANNEL_GROUPS[0],
        phase_by_repeat=(0.0, 2.0, 4.0),
        valid_by_repeat=(valid, np.ones(len(frequencies), dtype=bool),
                         np.ones(len(frequencies), dtype=bool)),
        acoustic_crossover=AcousticCrossoverConfig(
            hpf=AcousticFilter(400.0, "Linkwitz-Riley", 24.0)
        ),
    )
    captured = {}

    def fake_optimizer(frequency_hz, responses, *, active_masks,
                       delay_candidates_ms, phase_repeatability=None,
                       allow_polarity_inversion=True, max_iterations=20,
                       alignment_scope="all_emitters"):
        captured["frequency_hz"] = frequency_hz.copy()
        captured["responses"] = responses.copy()
        captured["active_masks"] = active_masks.copy()
        captured["phase_repeatability"] = phase_repeatability.copy()
        captured["alignment_scope"] = alignment_scope
        return SystemAlignmentResult(
            emitters=(), score=0.0, iterations=0, converged=False,
            evaluated_candidates=0, overlap_bin_count=3,
            common_delay_offset_ms=0.0, reference_channel_group=(2,),
            phase_model="test", phase_model_verified=False,
            coherence_was_supplied=False, optimization_method="test",
            alignment_scope=alignment_scope,
        )

    monkeypatch.setattr(integration, "optimize_system_alignment", fake_optimizer)
    result = integration.optimize_measured_system(
        sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
    )

    expected_mean = np.mean(np.exp(1j * np.deg2rad([0.0, 2.0, 4.0])))
    assert captured["alignment_scope"] == "front_stage"
    assert result.acoustic_crossover_fingerprint is not None
    assert len(result.crossover_diagnostics) == 1
    assert result.crossover_diagnostics[0].filter_kind == "HPF"
    assert result.crossover_diagnostics[0].status == "no_directional_trend"
    assert np.count_nonzero(captured["active_masks"][0]) == len(frequencies) - 6
    assert captured["phase_repeatability"].shape == (7, len(frequencies))
    assert not captured["phase_repeatability"][0, ~captured["active_masks"][0]].any()
    np.testing.assert_allclose(
        captured["phase_repeatability"][0, captured["active_masks"][0]],
        sessions[0].repeatability_result.report.phase_consistency[captured["active_masks"][0]],
        rtol=0.0, atol=1e-12,
    )
    np.testing.assert_allclose(
        captured["responses"][0, captured["active_masks"][0]],
        expected_mean, rtol=0.0, atol=1e-12,
    )
    assert np.all(captured["responses"][0, ~captured["active_masks"][0]] == 0.0)





def test_system_optimizer_requires_explicit_acoustic_crossover_metadata():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    sessions[3] = _accepted_session(
        "missing_crossover", frequencies,
        channel_group=A10D_EMITTER_CHANNEL_GROUPS[3],
        acoustic_crossover=None,
    )
    with pytest.raises(ValueError, match="declare acoustic HPF/LPF metadata"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )


def test_acoustic_crossover_configuration_validates_and_fingerprints_off_state():
    off = AcousticCrossoverConfig()
    hpf = AcousticCrossoverConfig(
        hpf=AcousticFilter(400.0, "Linkwitz-Riley", 24.0)
    )
    assert off.fingerprint() != hpf.fingerprint()
    assert off.fingerprint() == AcousticCrossoverConfig().fingerprint()
    with pytest.raises(ValueError, match="below acoustic LPF"):
        AcousticCrossoverConfig(
            hpf=AcousticFilter(500.0, "Butterworth", 12.0),
            lpf=AcousticFilter(400.0, "Butterworth", 12.0),
        )
    with pytest.raises(ValueError, match="positive"):
        AcousticFilter(0.0, "Butterworth", 24.0)



@pytest.mark.parametrize("field,value", [
    ("microphone_position_fingerprint", "mic-seat-moved-v1"),
    ("reference_path_fingerprint", "different-reference-path-v1"),
    ("timebase_reference_fingerprint", "different-timebase-method-v1"),
    ("dsp_state_fingerprint", "different-dsp-state-v1"),
    ("playback_level_reference_fingerprint", "different-level-reference-v1"),
    ("playback_level_dbfs", -33.0),
    ("signal_chain_fingerprint", "different-signal-chain-v1"),
])
def test_system_optimizer_rejects_each_changed_full_acquisition_invariant(field, value):
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    altered = _summation_context(frequencies, **{field: value})
    sessions[5] = _accepted_session(
        "changed_context", frequencies,
        channel_group=A10D_EMITTER_CHANNEL_GROUPS[5],
        summation_context=altered,
    )
    with pytest.raises(ValueError, match="summation measurement context"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )



def test_system_optimizer_accepts_independent_emitter_sweep_levels_with_common_marker_level():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    levels = (-33.0, -36.0, -30.0, -39.0, -33.0, -36.0, -30.0)
    for index, level in enumerate(levels):
        sessions[index] = _accepted_session(
            f"emitter_{index}", frequencies,
            channel_group=A10D_EMITTER_CHANNEL_GROUPS[index],
            sweep_level_dbfs=level,
        )
    result = optimize_measured_system(
        sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
    )
    assert len(result.emitters) == 7
    assert {session.selected_level_dbfs for session in sessions} == set(levels)
    assert all(
        session.summation_context.reference_marker_level_dbfs == -36.0
        for session in sessions
    )



def test_phase_optimizer_does_not_require_linearity_before_final_sum_validation():
    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    for session in sessions:
        session._linearity_validation = None
    result = optimize_measured_system(
        sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        alignment_scope="front_stage",
    )
    assert result.alignment_scope == "front_stage"


def test_front_subwoofer_integration_still_requires_linearity_evidence():
    frequencies = np.linspace(45.0, 180.0, 80)
    baseline = A10DDSPState(
        tuple((index, A10DEmitterDSPState(0.0, 0, 0)) for index in range(7)),
        user_confirmed=True,
    )
    context = _summation_context(frequencies, dsp_state_fingerprint=baseline.fingerprint())
    sessions = [
        _accepted_session(
            f"emitter_{index}", frequencies,
            channel_group=A10D_EMITTER_CHANNEL_GROUPS[index],
            summation_context=context,
        )
        for index in range(7)
    ]
    sessions[4]._linearity_validation = None
    with pytest.raises(RuntimeError, match="multi-level linearity validation"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([0.0]),
            alignment_scope="front_subwoofer_rigid",
            current_dsp_state=baseline,
        )


def test_rigid_integration_rejects_stale_linearity_reference_path():
    frequencies = np.linspace(45.0, 180.0, 80)
    baseline = A10DDSPState(
        tuple((index, A10DEmitterDSPState(0.0, 0, 0)) for index in range(7)),
        user_confirmed=True,
    )
    context = _summation_context(frequencies, dsp_state_fingerprint=baseline.fingerprint())
    sessions = [
        _accepted_session(
            f"emitter_{index}", frequencies, phase_deg=index * 3,
            channel_group=A10D_EMITTER_CHANNEL_GROUPS[index],
            summation_context=context,
        )
        for index in range(7)
    ]
    evidence = sessions[2].linearity_validation
    sessions[2]._linearity_validation = replace(
        evidence, reference_path_fingerprint="stale-right-cdt-path"
    )
    with pytest.raises(ValueError, match="stale multi-level linearity reference path"):
        optimize_measured_system(
            sessions, delay_candidates_ms=np.array([0.0]),
            alignment_scope="front_subwoofer_rigid",
            current_dsp_state=baseline,
        )


def test_system_optimizer_defaults_to_front_stage_scope_and_can_opt_in_all_emitters():
    import awave_phasealign.system_session_optimizer as integration

    frequencies = np.linspace(100.0, 1000.0, 32)
    sessions = _seven_sessions(frequencies)
    observed = []
    observed_delay_grids = []

    def fake_optimizer(frequency_hz, responses, *, active_masks,
                       delay_candidates_ms, phase_repeatability=None,
                       allow_polarity_inversion=True, max_iterations=20,
                       alignment_scope="all_emitters"):
        observed.append(alignment_scope)
        observed_delay_grids.append(np.asarray(delay_candidates_ms).copy())
        return SystemAlignmentResult(
            emitters=(), score=0.0, iterations=0, converged=False,
            evaluated_candidates=0, overlap_bin_count=3,
            common_delay_offset_ms=0.0, reference_channel_group=(2,),
            phase_model="test", phase_model_verified=False,
            coherence_was_supplied=False, optimization_method="test",
            alignment_scope=alignment_scope,
        )

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(integration, "optimize_system_alignment", fake_optimizer)
        integration.optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        )
        integration.optimize_measured_system(
            sessions, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
            alignment_scope="all_emitters",
        )
    finally:
        monkeypatch.undo()
    assert observed == ["front_stage", "all_emitters"]
    assert all(np.array_equal(grid, np.array([0.0])) for grid in observed_delay_grids)



def test_system_optimizer_supports_rigid_front_subwoofer_scope_with_confirmed_dsp_baseline():
    frequencies = np.linspace(45.0, 180.0, 80)
    baseline = A10DDSPState(
        tuple((index, A10DEmitterDSPState(0.0, 0, 0)) for index in range(7)),
        user_confirmed=True,
    )
    shared_context = _summation_context(
        frequencies, dsp_state_fingerprint=baseline.fingerprint(),
    )
    sessions = [
        _accepted_session(
            f"emitter_{index}", frequencies, phase_deg=index * 3,
            channel_group=A10D_EMITTER_CHANNEL_GROUPS[index],
            summation_context=shared_context,
        )
        for index in range(7)
    ]
    result = optimize_measured_system(
        sessions,
        delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        alignment_scope="front_subwoofer_rigid",
        current_dsp_state=baseline,
    )
    assert isinstance(result, RigidGroupDelayResult)
    assert result.objective_emitter_indices == (2, 3, 6)
    assert result.front_block_emitter_indices == (0, 1, 2, 3)
    assert result.subwoofer_emitter_indices == (6,)
    assert result.alignment_scope == "front_subwoofer_rigid"
    assert result.source_dsp_state_fingerprint == baseline.fingerprint()
    assert result.acoustic_crossover_fingerprint
    assert isinstance(result.crossover_diagnostics, tuple)
    assert result.delay_shifts_ms == (0.0,) * 7
    assert result.target_delays_ms == (0.0,) * 7


def test_system_optimizer_requires_confirmed_complete_baseline_for_rigid_scope():
    frequencies = np.linspace(45.0, 180.0, 80)
    sessions = _seven_sessions(frequencies)
    baseline = A10DDSPState(
        tuple((index, A10DEmitterDSPState(0.0, 0, 0)) for index in range(7)),
        user_confirmed=False,
    )
    with pytest.raises(RuntimeError, match="not explicitly user-confirmed"):
        optimize_measured_system(
            sessions,
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
            alignment_scope="front_subwoofer_rigid",
            current_dsp_state=baseline,
        )



def test_rigid_delay_optimizer_excludes_bins_without_repeatable_phase():
    from awave_phasealign.rigid_group_delay import optimize_front_subwoofer_rigid_delay

    frequencies = np.linspace(40.0, 180.0, 40)
    responses = np.ones((7, len(frequencies)), dtype=np.complex128)
    masks = np.zeros(responses.shape, dtype=bool)
    masks[[2, 3, 6]] = True
    repeatability = np.ones(responses.shape, dtype=float)
    repeatability[6, 10:15] = 0.0
    result = optimize_front_subwoofer_rigid_delay(
        frequencies, responses,
        active_masks=masks,
        current_delay_ms=np.zeros(7),
        shift_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        phase_repeatability=repeatability,
    )
    assert result.phase_repeatability_was_supplied
    assert result.overlap_bin_count == 35



def test_rigid_scope_rejects_dsp_baseline_that_differs_from_measurement_context():
    frequencies = np.linspace(45.0, 180.0, 80)
    sessions = _seven_sessions(frequencies)
    baseline = A10DDSPState(
        tuple((index, A10DEmitterDSPState(0.0, 0, 0)) for index in range(7)),
        user_confirmed=True,
    )
    with pytest.raises(ValueError, match="does not match the DSP state used"):
        optimize_measured_system(
            sessions,
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
            alignment_scope="front_subwoofer_rigid",
            current_dsp_state=baseline,
        )



def test_rear_pair_scope_uses_only_tonemix_objective_and_confirmed_state():
    frequencies = np.linspace(80.0, 500.0, 64)
    baseline = A10DDSPState(
        tuple((i, A10DEmitterDSPState(float(i) * 0.25, 0, 0)) for i in range(7)),
        user_confirmed=True,
    )
    context = _summation_context(frequencies, dsp_state_fingerprint=baseline.fingerprint())
    sessions = [
        _accepted_session(
            f"emitter_{i}", frequencies, phase_deg=i * 4,
            channel_group=A10D_EMITTER_CHANNEL_GROUPS[i],
            summation_context=context,
        )
        for i in range(7)
    ]
    result = optimize_measured_system(
        sessions, delay_candidates_ms=np.array([-0.5, 0.0, 0.5]),
        alignment_scope="rear_pair_isolated", current_dsp_state=baseline,
    )
    assert result.alignment_scope == "rear_pair_isolated"
    assert result.objective_emitter_indices == (4, 5)
    assert result.source_dsp_state_fingerprint == baseline.fingerprint()
    assert result.delay_shifts_ms == (0.0,) * 7
    assert result.target_delays_ms == tuple(float(i) * 0.25 for i in range(7))
    assert result.phase_repeatability_was_supplied
