"""Build the common A10D acquisition context from measured setup evidence.

The context is deliberately derived from actual selected endpoints, driver-
confirmed formats, microphone calibration, DSP baseline and protocol settings.
No fingerprint is accepted from the caller.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math

import numpy as np

from .a10d_dsp_state import A10DDSPState
from .audio_backend import AudioDevice, AudioFormat
from .microphone_calibration import MicrophoneCalibration
from .signal_protocol import ProtocolConfig, build_protocol
from .summation_context import (
    SummationMeasurementContext,
    frequency_grid_fingerprint,
)


class MeasurementContextError(ValueError):
    """The common measurement environment is incomplete or inconsistent."""


def _digest(payload: object) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _device_identity(device: AudioDevice, direction: str) -> dict:
    return {
        "direction": direction,
        "identity_key": device.identity_key,
        "host_api": device.host_api,
        "name": device.name,
        "max_input_channels": device.max_input_channels,
        "max_output_channels": device.max_output_channels,
        "default_sample_rate": round(device.default_sample_rate, 3),
    }


def _format_identity(audio_format: AudioFormat) -> dict:
    return {
        "sample_rate": audio_format.sample_rate,
        "channels": audio_format.channels,
        "dtype": audio_format.dtype,
        "exclusive": audio_format.exclusive,
    }


def _protocol_frequency_grid(config: ProtocolConfig) -> np.ndarray:
    """Reproduce the exact FFT grid used by the current sweep FRF estimator."""
    protocol = build_protocol(config, sweep_channel="left")
    excitation = protocol.stereo[
        protocol.sweep_start_sample:
        protocol.sweep_start_sample + protocol.sweep_length_samples,
        0,
    ]
    pre_samples = round(0.075 * protocol.sample_rate)
    post_samples = round(0.500 * protocol.sample_rate)
    segment_length = pre_samples + len(excitation) + post_samples
    fft_length = 1 << (segment_length - 1).bit_length()
    return np.fft.rfftfreq(fft_length, d=1.0 / protocol.sample_rate)


def build_a10d_summation_context(
    *,
    workflow,
    emitter_index: int,
    current_dsp_state: A10DDSPState,
    microphone_position_description: str,
    microphone_position_fixed: bool,
    input_device: AudioDevice,
    output_device: AudioDevice,
    input_format: AudioFormat,
    output_format: AudioFormat,
    input_channel: int,
    microphone_calibration: MicrophoneCalibration,
    protocol_config: ProtocolConfig | None = None,
    microphone_position_offset_mm: tuple[float, float, float] | None = None,
    microphone_position_orientation_deg: tuple[float, float, float] | None = None,
) -> SummationMeasurementContext:
    """Create one reusable context after the selected emitter route is confirmed.

    The position description is an explicit user attestation, not a measured
    coordinate. The same description and fixed-position attestation must be
    used for all seven individual sweeps.
    """
    from .session_preparation import SessionPreparationError, _confirmed_route

    if type(emitter_index) is not int or not 0 <= emitter_index < 7:
        raise MeasurementContextError("emitter_index must be from 0 through 6")
    if not isinstance(current_dsp_state, A10DDSPState):
        raise TypeError("current_dsp_state must be an A10DDSPState")
    try:
        current_dsp_state.require_confirmed_complete()
    except RuntimeError as exc:
        raise MeasurementContextError(str(exc)) from exc
    if not isinstance(microphone_position_description, str):
        raise TypeError("microphone_position_description must be text")
    position = " ".join(microphone_position_description.split())
    if len(position) < 8:
        raise MeasurementContextError(
            "describe the exact microphone position in at least eight characters"
        )
    if not isinstance(microphone_position_fixed, bool) or not microphone_position_fixed:
        raise MeasurementContextError(
            "confirm that the microphone remains fixed in the same position for all seven sweeps"
        )
    if not isinstance(input_device, AudioDevice) or not isinstance(output_device, AudioDevice):
        raise TypeError("selected input_device and output_device are required")
    if input_device.transient_id == output_device.transient_id:
        raise MeasurementContextError("microphone input and playback output must be separate endpoints")
    if not isinstance(input_format, AudioFormat) or not isinstance(output_format, AudioFormat):
        raise TypeError("driver-confirmed input_format and output_format are required")
    if input_format.sample_rate != 48_000:
        raise MeasurementContextError("microphone capture must use 48,000 Hz")
    if input_format.channels > input_device.max_input_channels or input_device.max_input_channels < 1:
        raise MeasurementContextError("microphone format exceeds the selected input endpoint")
    if type(input_channel) is not int or not 0 <= input_channel < input_format.channels:
        raise MeasurementContextError("selected microphone input channel is not available")
    if (output_format.sample_rate != 48_000 or output_format.channels != 2
            or output_format.dtype != "float32"
            or output_device.max_output_channels < 2):
        raise MeasurementContextError(
            "playback requires driver-confirmed 48 kHz stereo float32"
        )
    if not isinstance(microphone_calibration, MicrophoneCalibration):
        raise MeasurementContextError("a validated microphone calibration file is required")

    config = protocol_config or ProtocolConfig()
    if not isinstance(config, ProtocolConfig):
        raise TypeError("protocol_config must be a ProtocolConfig")
    config.validate()
    if config.sample_rate != 48_000:
        raise MeasurementContextError("A10D acquisition protocol requires 48,000 Hz")
    if not math.isfinite(config.marker_level) or not 0.0 < config.marker_level <= 0.5:
        raise MeasurementContextError("timing marker level is outside the supported digital range")

    # The route validator proves that the right-CDT reference marker path is
    # explicitly confirmed for the current individual-emitter stage.
    try:
        _confirmed_route(workflow, emitter_index)
    except SessionPreparationError as exc:
        raise MeasurementContextError(str(exc)) from exc
    dsp_fingerprint = current_dsp_state.fingerprint()
    calibration_identity = {
        "fingerprint": microphone_calibration.fingerprint,
        "orientation_deg": microphone_calibration.orientation_deg,
        "source_sha256": microphone_calibration.source_sha256,
        "source_name": microphone_calibration.source_name,
    }
    input_identity = _device_identity(input_device, "capture")
    output_identity = _device_identity(output_device, "playback")
    input_format_identity = _format_identity(input_format)
    output_format_identity = _format_identity(output_format)
    protocol_identity = asdict(config)

    microphone_position_fingerprint = _digest({
        "description": position.casefold(),
        "fixed_for_all_seven_sweeps": True,
    })
    reference_path_fingerprint = _digest({
        "reference": "right_cdt_es02a",
        "playback_input": "right",
        "dsp_output": 2,
        "route_contract": "right_input_to_output_2",
    })
    marker_protocol = {
        "sample_rate": config.sample_rate,
        "pre_roll_s": config.pre_roll_s,
        "marker_duration_s": config.marker_duration_s,
        "marker_gap_s": config.marker_gap_s,
        "marker_post_gap_s": config.marker_post_gap_s,
        "marker_start_hz": config.marker_start_hz,
        "marker_end_hz": config.marker_end_hz,
        "marker_level": config.marker_level,
    }
    timebase_reference_fingerprint = _digest({
        "method": "two-acoustic-markers-around-sweep",
        "parameters": marker_protocol,
    })
    playback_level_reference_fingerprint = _digest({
        "sample_rate": config.sample_rate,
        "marker_peak_amplitude": config.marker_level,
        "marker_peak_dbfs": 20.0 * math.log10(config.marker_level),
    })
    signal_chain_fingerprint = _digest({
        "input_device": input_identity,
        "output_device": output_identity,
        "input_format": input_format_identity,
        "output_format": output_format_identity,
        "input_channel": input_channel,
        "microphone_calibration": calibration_identity,
    })
    frequency_fingerprint = frequency_grid_fingerprint(
        _protocol_frequency_grid(config)
    )
    system_context_fingerprint = _digest({
        "schema": "awave-a10d-system-context-v1",
        "microphone_position": microphone_position_fingerprint,
        "reference_path": reference_path_fingerprint,
        "timebase": timebase_reference_fingerprint,
        "dsp_state": dsp_fingerprint,
        "playback_level": playback_level_reference_fingerprint,
        "signal_chain": signal_chain_fingerprint,
        "frequency_grid": frequency_fingerprint,
        "protocol": protocol_identity,
    })
    return SummationMeasurementContext(
        system_context_fingerprint=system_context_fingerprint,
        microphone_position_fingerprint=microphone_position_fingerprint,
        reference_path_fingerprint=reference_path_fingerprint,
        timebase_reference_fingerprint=timebase_reference_fingerprint,
        dsp_state_fingerprint=dsp_fingerprint,
        playback_level_reference_fingerprint=playback_level_reference_fingerprint,
        playback_level_dbfs=20.0 * math.log10(config.marker_level),
        signal_chain_fingerprint=signal_chain_fingerprint,
        frequency_grid_fingerprint=frequency_fingerprint,
        microphone_position_offset_mm=microphone_position_offset_mm,
        microphone_position_orientation_deg=microphone_position_orientation_deg,
    )
