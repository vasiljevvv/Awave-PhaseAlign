import math

import pytest

from awave_phasealign.a10d_dsp_state import A10DDSPState, A10DEmitterDSPState
from awave_phasealign.a10d_guided_plan import build_a10d_measurement_workflow_stages
from awave_phasealign.acoustic_crossover import AcousticCrossoverConfig
from awave_phasealign.audio_backend import AudioDevice, AudioFormat
from awave_phasealign.guided_workflow import GuidedWorkflow
from awave_phasealign.measurement_context import (
    MeasurementContextError, build_a10d_summation_context,
)
from awave_phasealign.microphone_calibration import parse_microphone_calibration


def _setup():
    crossovers = tuple(AcousticCrossoverConfig() for _ in range(7))
    workflow = GuidedWorkflow(build_a10d_measurement_workflow_stages(crossovers))
    workflow.confirm_current_stage(tuple(a.action_id for a in workflow.pending_actions))
    workflow.advance()
    workflow.confirm_current_stage(tuple(a.action_id for a in workflow.pending_actions))
    dsp = A10DDSPState(tuple(
        (index, A10DEmitterDSPState(0.0, 0, 0)) for index in range(7)
    ), user_confirmed=True)
    input_device = AudioDevice(
        3, 0, "USB Measurement Mic", "Windows WASAPI",
        1, 0, 48000.0, False, False,
    )
    output_device = AudioDevice(
        5, 0, "Laptop Headphones", "Windows WASAPI",
        0, 2, 48000.0, False, False,
    )
    calibration = parse_microphone_calibration(
        "# orientation_deg=0\n20,0\n100,0.2\n1000,0.4\n20000,0.5",
        source_name="EM-01_0deg.txt", orientation_deg=0,
    )
    return workflow, dsp, input_device, output_device, calibration


def _build(data, **overrides):
    workflow, dsp, input_device, output_device, calibration = data
    values = dict(
        workflow=workflow,
        emitter_index=0,
        current_dsp_state=dsp,
        microphone_position_description="Microphone fixed at driver head position",
        microphone_position_fixed=True,
        input_device=input_device,
        output_device=output_device,
        input_format=AudioFormat(48000, 1, "float32"),
        output_format=AudioFormat(48000, 2, "float32"),
        input_channel=0,
        microphone_calibration=calibration,
    )
    values.update(overrides)
    return build_a10d_summation_context(**values)


def test_context_is_derived_from_confirmed_route_and_actual_acquisition_evidence():
    context = _build(_setup())
    assert context.dsp_state_fingerprint.startswith("a10d-dsp-state-v1:")
    assert context.playback_level_dbfs == pytest.approx(20 * math.log10(0.18))
    assert len(context.frequency_grid_fingerprint) == 64
    assert context.fingerprint()


def test_context_changes_when_microphone_position_or_signal_chain_changes():
    data = _setup()
    original = _build(data)
    moved = _build(data, microphone_position_description="Microphone fixed on passenger headrest")
    changed_chain = _build(data, input_format=AudioFormat(48000, 1, "int16"))
    assert original.system_context_fingerprint != moved.system_context_fingerprint
    assert original.signal_chain_fingerprint != changed_chain.signal_chain_fingerprint
    assert original.frequency_grid_fingerprint == moved.frequency_grid_fingerprint


def test_context_requires_fixed_position_attestation_and_valid_protocol_endpoints():
    data = _setup()
    with pytest.raises(MeasurementContextError, match="remains fixed"):
        _build(data, microphone_position_fixed=False)
    with pytest.raises(MeasurementContextError, match="48,000 Hz"):
        _build(data, input_format=AudioFormat(44100, 1, "float32"))
    with pytest.raises(MeasurementContextError, match="48 kHz stereo float32"):
        _build(data, output_format=AudioFormat(48000, 2, "int16"))
    with pytest.raises(MeasurementContextError, match="at least eight"):
        _build(data, microphone_position_description="seat")
    with pytest.raises(MeasurementContextError, match="input channel"):
        _build(data, input_channel=1)


def test_context_endpoint_fingerprint_ignores_transient_portaudio_indexes():
    data = _setup()
    original = _build(data)
    input_device = data[2]
    output_device = data[3]
    same_input = AudioDevice(
        99, 7, input_device.name, input_device.host_api,
        input_device.max_input_channels, input_device.max_output_channels,
        input_device.default_sample_rate, False, False,
    )
    same_output = AudioDevice(
        101, 7, output_device.name, output_device.host_api,
        output_device.max_input_channels, output_device.max_output_channels,
        output_device.default_sample_rate, False, False,
    )
    refreshed = _build(data, input_device=same_input, output_device=same_output)
    assert refreshed.signal_chain_fingerprint == original.signal_chain_fingerprint
    assert refreshed.system_context_fingerprint == original.system_context_fingerprint

    different_input = AudioDevice(
        99, 7, "Different USB Microphone", input_device.host_api,
        input_device.max_input_channels, input_device.max_output_channels,
        input_device.default_sample_rate, False, False,
    )
    changed = _build(data, input_device=different_input)
    assert changed.signal_chain_fingerprint != original.signal_chain_fingerprint
    assert changed.system_context_fingerprint != original.system_context_fingerprint


def test_context_requires_current_confirmed_individual_route():
    data = _setup()
    data[0].advance()
    # Advancing alone preserves the previously confirmed route snapshot.
    # A newly confirmed route for the next emitter changes that snapshot and
    # must invalidate the previous emitter's context.
    data[0].confirm_current_stage(tuple(a.action_id for a in data[0].pending_actions))
    with pytest.raises((MeasurementContextError, RuntimeError), match="route|routing"):
        _build(data)


def test_context_accepts_and_preserves_measured_microphone_position():
    context = _build(
        _setup(),
        microphone_position_offset_mm=(4.0, -2.0, 1.0),
        microphone_position_orientation_deg=(0.0, 1.0, -1.0),
    )
    assert context.microphone_position_offset_mm == (4.0, -2.0, 1.0)
    assert context.microphone_position_orientation_deg == (0.0, 1.0, -1.0)
