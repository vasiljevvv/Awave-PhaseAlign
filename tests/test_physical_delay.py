import numpy as np
import pytest

from awave_phasealign.physical_delay import derive_acoustic_delay_targets
from awave_phasealign.summation_context import SummationMeasurementContext


def _delay_context(*, dsp="confirmed-dsp-state-v1", system="same-system-v1", **changes):
    values = {
        "system_context_fingerprint": system,
        "microphone_position_fingerprint": "mic-position-v1",
        "reference_path_fingerprint": "right-cdt-reference-v1",
        "timebase_reference_fingerprint": "right-cdt-bracketed-timebase-v1",
        "dsp_state_fingerprint": dsp,
        "playback_level_reference_fingerprint": "marker-level-v1",
        "playback_level_dbfs": -36.0,
        "signal_chain_fingerprint": "usb-mic-chain-v1",
        "frequency_grid_fingerprint": "sweep-grid-v1",
    }
    values.update(changes)
    return SummationMeasurementContext(**values)


def test_microphone_arrivals_calculate_all_seven_delays_without_geometry():
    arrivals = np.array([
        [3.0, 3.01, 2.99], [4.0, 4.01, 3.99],
        [3.5, 3.49, 3.51], [3.6, 3.61, 3.59],
        [4.2, 4.19, 4.21], [4.3, 4.31, 4.29],
        [5.0, 5.01, 4.99],
    ])
    result = derive_acoustic_delay_targets(arrivals, np.zeros(7), max_relative_uncertainty_ms=0.05)
    assert result.target_delays_ms == pytest.approx((2.0, 1.0, 1.5, 1.4, 0.8, 0.7, 0.0))
    assert result.geometry_residual_ms is None
    assert result.sound_speed_m_s is None
    assert result.measurement_count == 3
    assert result.method == "microphone_arrival_median_with_repeatability_bound"


def test_existing_delays_are_removed_from_measured_arrival_before_recalculation():
    arrivals = np.array([
        [5.0, 5.01, 4.99], [4.0, 4.01, 3.99],
        [4.5, 4.49, 4.51], [4.6, 4.61, 4.59],
        [5.2, 5.19, 5.21], [5.3, 5.31, 5.29],
        [6.0, 6.01, 5.99],
    ])
    current = np.array([2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    result = derive_acoustic_delay_targets(arrivals, current, max_relative_uncertainty_ms=0.05)
    assert result.target_delays_ms[0] == pytest.approx(3.0)
    assert result.target_delays_ms[1] == pytest.approx(3.0)
    assert result.target_delays_ms[2] == pytest.approx(1.5)


def test_microphone_delay_calculation_rejects_unrepeatable_arrivals():
    arrivals = np.tile(np.array([1.0, 2.0, 3.0])[:, None], (1, 7)).T
    arrivals[0, 0] += 0.2
    with pytest.raises(ValueError, match="repeatability is insufficient"):
        derive_acoustic_delay_targets(arrivals, np.zeros(7), max_relative_uncertainty_ms=0.05)


def test_microphone_delay_calculation_requires_all_seven_emitters_and_three_repeats():
    with pytest.raises(ValueError, match="shape"):
        derive_acoustic_delay_targets(np.zeros((7, 2)), np.zeros(7), max_relative_uncertainty_ms=0.05)
    with pytest.raises(ValueError, match="all seven emitters"):
        derive_acoustic_delay_targets(
            np.zeros((7, 3)), np.zeros(7), participating_emitter_indices=(0, 1),
            max_relative_uncertainty_ms=0.05,
        )


def test_microphone_delay_targets_respect_a10d_limits():
    arrivals = np.array([
        [0.0, 0.0, 0.0], [20.0, 20.0, 20.0],
        [2.0, 2.0, 2.0], [3.0, 3.0, 3.0],
        [4.0, 4.0, 4.0], [5.0, 5.0, 5.0],
        [6.0, 6.0, 6.0],
    ])
    with pytest.raises(ValueError, match="cannot fit"):
        derive_acoustic_delay_targets(arrivals, np.zeros(7), max_relative_uncertainty_ms=0.01)



def test_arrival_detector_uses_first_sustained_arrival_not_later_larger_reflection():
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import arrival_latency_from_capture

    sample_rate = 48_000
    ir_start = 10_000.0
    impulse = np.zeros(7_200, dtype=np.float64)
    impulse[3_500:3_560] = 0.02       # weak direct arrival
    impulse[3_800:3_900] = 1.0        # stronger later reflection
    deconvolution = SimpleNamespace(
        impulse_response=impulse,
        sample_rate=sample_rate,
        ir_start_sample=ir_start,
        expected_linear_peak_sample=ir_start + 3_500,
        detected_peak_sample=ir_start + 3_800,
    )
    analysis = SimpleNamespace(
        capture_quality_ready=True,
        quality_report=SimpleNamespace(accepted=True),
        deconvolution=deconvolution,
    )
    assert arrival_latency_from_capture(analysis) == pytest.approx(0.0, abs=0.15)


def test_arrival_detector_resolves_fractional_sample_shifts_on_a_bandlimited_pulse():
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import arrival_latency_from_capture

    sample_rate = 48_000
    ir_start = 10_000.0
    sample = np.arange(7_200, dtype=np.float64)
    shifts = (0.0, 0.2, 0.4, 0.6, 0.8)
    estimates = []
    for shift in shifts:
        relative = sample - (3_500.0 + shift)
        pulse = np.exp(-0.5 * (relative / 18.0) ** 2) * np.cos(
            2.0 * np.pi * 6_000.0 * relative / sample_rate
        )
        deconvolution = SimpleNamespace(
            impulse_response=pulse,
            sample_rate=sample_rate,
            ir_start_sample=ir_start,
            expected_linear_peak_sample=ir_start + 3_500.0,
            detected_peak_sample=ir_start + 3_500.0 + shift,
        )
        analysis = SimpleNamespace(
            capture_quality_ready=True,
            quality_report=SimpleNamespace(accepted=True),
            deconvolution=deconvolution,
        )
        estimates.append(arrival_latency_from_capture(analysis))

    measured_sample_shifts = (
        np.asarray(estimates) - estimates[0]
    ) * sample_rate / 1_000.0
    assert measured_sample_shifts == pytest.approx(shifts, abs=0.12)



def test_arrival_detector_rejects_weak_direct_arrival_hidden_by_stronger_reflection():
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import arrival_latency_from_capture

    sample_rate = 48_000
    ir_start = 10_000.0
    sample = np.arange(7_200, dtype=np.float64)
    direct_relative = sample - 3_500.0
    reflection_relative = sample - 3_800.0
    impulse = (
        0.005 * np.exp(-0.5 * (direct_relative / 18.0) ** 2)
        * np.cos(2.0 * np.pi * 6_000.0 * direct_relative / sample_rate)
        + np.exp(-0.5 * (reflection_relative / 18.0) ** 2)
        * np.cos(2.0 * np.pi * 6_000.0 * reflection_relative / sample_rate)
    )
    analysis = SimpleNamespace(
        capture_quality_ready=True,
        quality_report=SimpleNamespace(accepted=True),
        deconvolution=SimpleNamespace(
            impulse_response=impulse,
            sample_rate=sample_rate,
            ir_start_sample=ir_start,
            expected_linear_peak_sample=ir_start + 3_500.0,
            detected_peak_sample=ir_start + 3_800.0,
        ),
    )
    with pytest.raises(ValueError, match="ambiguous"):
        arrival_latency_from_capture(analysis)


def test_arrival_detector_rejects_when_noise_floor_masks_direct_arrival_threshold():
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import arrival_latency_from_capture

    sample_rate = 48_000
    ir_start = 10_000.0
    sample = np.arange(7_200, dtype=np.float64)
    rng = np.random.default_rng(20261208)
    impulse = rng.normal(0.0, 0.02, size=len(sample))
    direct_relative = sample - 3_500.0
    reflection_relative = sample - 3_800.0
    impulse += (
        0.05 * np.exp(-0.5 * (direct_relative / 18.0) ** 2)
        * np.cos(2.0 * np.pi * 6_000.0 * direct_relative / sample_rate)
        + np.exp(-0.5 * (reflection_relative / 18.0) ** 2)
        * np.cos(2.0 * np.pi * 6_000.0 * reflection_relative / sample_rate)
    )
    analysis = SimpleNamespace(
        capture_quality_ready=True,
        quality_report=SimpleNamespace(accepted=True),
        deconvolution=SimpleNamespace(
            impulse_response=impulse,
            sample_rate=sample_rate,
            ir_start_sample=ir_start,
            expected_linear_peak_sample=ir_start + 3_500.0,
            detected_peak_sample=ir_start + 3_800.0,
        ),
    )
    with pytest.raises(ValueError, match="noise floor masks"):
        arrival_latency_from_capture(analysis)


def test_arrival_detector_rejects_missing_or_unqualified_ir():
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import arrival_latency_from_capture

    with pytest.raises(ValueError, match="quality gates"):
        arrival_latency_from_capture(SimpleNamespace(capture_quality_ready=False))
    with pytest.raises(ValueError, match="deconvolved impulse"):
        arrival_latency_from_capture(SimpleNamespace(
            capture_quality_ready=True,
            quality_report=SimpleNamespace(accepted=True),
            deconvolution=None,
        ))


def test_delay_targets_can_be_assembled_from_seven_matching_measurement_sessions():
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import derive_acoustic_delay_targets_from_sessions

    base = np.array([3.0, 4.0, 3.5, 3.6, 4.2, 4.3, 5.0])
    groups = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    sessions = tuple(SimpleNamespace(
        channel_group=group,
        system_context_fingerprint="same-system-v1",
        summation_context=_delay_context(),
        arrival_times_ms=tuple((base[index] + delta) for delta in (0.0, 0.01, -0.01)),
        responses=(object(), object(), object()),
        repeatability_result=SimpleNamespace(accepted=True),
    ) for index, group in enumerate(groups))
    result = derive_acoustic_delay_targets_from_sessions(
        sessions, np.zeros(7), max_relative_uncertainty_ms=0.05,
    )
    assert result.measurement_count == 3
    assert result.target_delays_ms == pytest.approx((2.0, 1.0, 1.5, 1.4, 0.8, 0.7, 0.0))


def test_delay_targets_reject_sessions_with_different_dsp_state_fingerprints():
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import derive_acoustic_delay_targets_from_sessions

    groups = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    sessions = tuple(SimpleNamespace(
        channel_group=group,
        system_context_fingerprint="same-system-v1",
        summation_context=_delay_context(dsp=f"dsp-{index}"),
        arrival_times_ms=(1.0, 1.0, 1.0),
        responses=(object(), object(), object()),
        repeatability_result=SimpleNamespace(accepted=True),
    ) for index, group in enumerate(groups))
    with pytest.raises(ValueError, match="different DSP-state fingerprints"):
        derive_acoustic_delay_targets_from_sessions(
            sessions, np.zeros(7), max_relative_uncertainty_ms=0.05,
        )


def test_delay_targets_reject_sessions_with_different_system_contexts():
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import derive_acoustic_delay_targets_from_sessions

    groups = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    sessions = tuple(SimpleNamespace(
        channel_group=group,
        system_context_fingerprint=f"system-{index}",
        summation_context=_delay_context(system=f"system-{index}"),
        arrival_times_ms=(1.0, 1.0, 1.0),
        responses=(object(), object(), object()),
        repeatability_result=SimpleNamespace(accepted=True),
    ) for index, group in enumerate(groups))
    with pytest.raises(ValueError, match="same system measurement context"):
        derive_acoustic_delay_targets_from_sessions(
            sessions, np.zeros(7), max_relative_uncertainty_ms=0.05,
        )




@pytest.mark.parametrize(
    ("changed_field", "changed_value"),
    [
        ("microphone_position_fingerprint", "mic-position-shifted"),
        ("reference_path_fingerprint", "different-reference-path"),
        ("timebase_reference_fingerprint", "unrelated-timebase"),
        ("playback_level_reference_fingerprint", "different-marker-level"),
        ("playback_level_dbfs", -30.0),
        ("signal_chain_fingerprint", "different-usb-chain"),
        ("frequency_grid_fingerprint", "different-sweep-grid"),
    ],
)
def test_physical_delay_rejects_sessions_with_mismatched_full_measurement_context(
    changed_field, changed_value,
):
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import derive_acoustic_delay_targets_from_sessions

    groups = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    sessions = []
    for index, group in enumerate(groups):
        context = _delay_context()
        if index == 4:
            context = _delay_context(**{changed_field: changed_value})
        sessions.append(SimpleNamespace(
            channel_group=group,
            system_context_fingerprint="same-system-v1",
            summation_context=context,
            arrival_times_ms=(1.0, 1.0, 1.0),
            responses=(object(), object(), object()),
            repeatability_result=SimpleNamespace(accepted=True),
        ))
    with pytest.raises(ValueError, match=f"{changed_field} differs"):
        derive_acoustic_delay_targets_from_sessions(
            tuple(sessions), np.zeros(7), max_relative_uncertainty_ms=0.05,
        )


def test_physical_delay_rejects_session_system_fingerprint_inconsistent_with_full_context():
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import derive_acoustic_delay_targets_from_sessions

    groups = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    sessions = tuple(SimpleNamespace(
        channel_group=group,
        system_context_fingerprint=("different-system" if index == 3 else "same-system-v1"),
        summation_context=_delay_context(),
        arrival_times_ms=(1.0, 1.0, 1.0),
        responses=(object(), object(), object()),
        repeatability_result=SimpleNamespace(accepted=True),
    ) for index, group in enumerate(groups))
    with pytest.raises(ValueError, match="does not match its full summation context"):
        derive_acoustic_delay_targets_from_sessions(
            sessions, np.zeros(7), max_relative_uncertainty_ms=0.05,
        )


def test_delay_targets_reject_sessions_without_passed_repeatability_gate():
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import derive_acoustic_delay_targets_from_sessions

    groups = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    sessions = tuple(SimpleNamespace(
        channel_group=group,
        system_context_fingerprint="same-system-v1",
        summation_context=_delay_context(),
        arrival_times_ms=(1.0, 1.0, 1.0),
        responses=(object(), object(), object()),
        repeatability_result=SimpleNamespace(accepted=(index != 2)),
    ) for index, group in enumerate(groups))
    with pytest.raises(ValueError, match="repeatability gate"):
        derive_acoustic_delay_targets_from_sessions(
            sessions, np.zeros(7), max_relative_uncertainty_ms=0.05,
        )



@pytest.mark.parametrize(
    ("displacement_mm", "expected_status", "expected_uncertainty_ms"),
    [
        (0.0, "within_5mm", 0.0),
        (5.0, "within_5mm", 2.0 * 0.005 / 343.0 * 1000.0),
        (7.5, "5_to_10mm", 2.0 * 0.0075 / 343.0 * 1000.0),
        (10.0, "5_to_10mm", 2.0 * 0.010 / 343.0 * 1000.0),
    ],
)
def test_position_drift_is_converted_to_conservative_pairwise_path_uncertainty(
    displacement_mm, expected_status, expected_uncertainty_ms,
):
    from awave_phasealign.microphone_position import assess_microphone_position_drift

    contexts = (_delay_context(
        microphone_position_offset_mm=(displacement_mm, 0.0, 0.0),
        microphone_position_orientation_deg=(0.0, 0.0, 0.0),
    ),)
    result = assess_microphone_position_drift(contexts)
    assert result.status == expected_status
    assert result.max_displacement_mm == pytest.approx(displacement_mm)
    assert result.relative_path_uncertainty_ms == pytest.approx(expected_uncertainty_ms)
    assert result.correction_applied_ms == 0.0


def test_position_drift_over_ten_mm_requires_remeasurement():
    from awave_phasealign.microphone_position import assess_microphone_position_drift

    contexts = (_delay_context(
        microphone_position_offset_mm=(10.01, 0.0, 0.0),
        microphone_position_orientation_deg=(0.0, 0.0, 0.0),
    ),)
    with pytest.raises(ValueError, match="do not combine"):
        assess_microphone_position_drift(contexts)


def test_position_orientation_change_over_three_degrees_requires_remeasurement():
    from awave_phasealign.microphone_position import assess_microphone_position_drift

    contexts = (_delay_context(
        microphone_position_offset_mm=(1.0, 0.0, 0.0),
        microphone_position_orientation_deg=(3.01, 0.0, 0.0),
    ),)
    with pytest.raises(ValueError, match="orientation changed"):
        assess_microphone_position_drift(contexts)


def test_delay_session_assembly_accounts_for_position_uncertainty_without_changing_raw_arrivals():
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import derive_acoustic_delay_targets_from_sessions

    base = np.array([3.0, 4.0, 3.5, 3.6, 4.2, 4.3, 5.0])
    groups = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    sessions = tuple(SimpleNamespace(
        channel_group=group,
        system_context_fingerprint="same-system-v1",
        summation_context=_delay_context(
            microphone_position_offset_mm=(5.0, 0.0, 0.0),
            microphone_position_orientation_deg=(0.0, 0.0, 0.0),
        ),
        arrival_times_ms=tuple(base[index] + delta for delta in (0.0, 0.01, -0.01)),
        responses=(object(), object(), object()),
        repeatability_result=SimpleNamespace(accepted=True),
    ) for index, group in enumerate(groups))
    result = derive_acoustic_delay_targets_from_sessions(
        sessions, np.zeros(7), max_relative_uncertainty_ms=0.05,
    )
    assert result.microphone_position_assessment.status == "within_5mm"
    assert result.microphone_position_assessment.relative_path_uncertainty_ms == pytest.approx(
        2.0 * 0.005 / 343.0 * 1000.0
    )
    assert result.arrival_uncertainty_ms[0] > 0.029
    assert result.microphone_position_assessment.correction_applied_ms == 0.0


def test_delay_session_assembly_rejects_mixed_position_tracking():
    from types import SimpleNamespace
    from awave_phasealign.physical_delay import derive_acoustic_delay_targets_from_sessions

    groups = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    sessions = tuple(SimpleNamespace(
        channel_group=group,
        system_context_fingerprint="same-system-v1",
        summation_context=_delay_context(**(
            {"microphone_position_offset_mm": (0.0, 0.0, 0.0),
             "microphone_position_orientation_deg": (0.0, 0.0, 0.0)}
            if index else {}
        )),
        arrival_times_ms=(1.0, 1.0, 1.0),
        responses=(object(), object(), object()),
        repeatability_result=SimpleNamespace(accepted=True),
    ) for index, group in enumerate(groups))
    with pytest.raises(ValueError, match="present for every"):
        derive_acoustic_delay_targets_from_sessions(
            sessions, np.zeros(7), max_relative_uncertainty_ms=0.05,
        )
