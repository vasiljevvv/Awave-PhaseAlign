"""Safe construction of the standard A10D individual capture protocol."""
from __future__ import annotations

import math

from ..audio_backend import AudioFormat
from ..session import MeasurementSession
from ..signal_protocol import ProtocolConfig, ProtocolSignal, build_protocol
from ..workflow import MeasurementState


def _validated_protocol_config(session: MeasurementSession, output_format: AudioFormat) -> ProtocolConfig:
    """Validate session readiness and return lightweight protocol parameters."""
    if not isinstance(session, MeasurementSession):
        raise TypeError("session must be a MeasurementSession")
    if not isinstance(output_format, AudioFormat):
        raise TypeError("output_format must be an AudioFormat")
    if session.state not in {
        MeasurementState.PLAYBACK_CAPTURE,
        MeasurementState.REPEAT_MEASUREMENT,
    }:
        raise RuntimeError("session must be in PLAYBACK_CAPTURE or REPEAT_MEASUREMENT")
    session.validate_guided_routing()
    if session.summation_context is None:
        raise ValueError("session has no confirmed shared summation context")
    if session.sweep_channel not in {"left", "right"}:
        raise ValueError("session has no confirmed individual sweep channel")
    if not session.routing_fingerprint:
        raise ValueError("session has no confirmed emitter routing fingerprint")
    if session.selected_level_dbfs is None:
        raise ValueError("successful fixed-level calibration is required")
    if output_format.sample_rate != 48_000:
        raise ValueError("A10D measurement playback currently requires 48,000 Hz")
    if output_format.channels != 2 or output_format.dtype != "float32":
        raise ValueError("measurement playback requires stereo float32 output")
    marker_level = 10.0 ** (session.summation_context.reference_marker_level_dbfs / 20.0)
    sweep_level = 10.0 ** (session.selected_level_dbfs / 20.0)
    if not all(math.isfinite(value) and 0.0 < value <= 0.5
               for value in (marker_level, sweep_level)):
        raise ValueError("calibrated marker or sweep level is outside the safe protocol range")
    return ProtocolConfig(sample_rate=48_000, marker_level=marker_level, sweep_level=sweep_level)


def validate_session_protocol(session: MeasurementSession, output_format: AudioFormat) -> None:
    """Check capture readiness without allocating waveform buffers."""
    _validated_protocol_config(session, output_format)


def build_session_protocol(session: MeasurementSession, output_format: AudioFormat) -> ProtocolSignal:
    """Build the 48 kHz marker/sweep protocol from accepted session calibration."""
    config = _validated_protocol_config(session, output_format)
    return build_protocol(config, sweep_channel=session.sweep_channel)


def prepare_session_capture(session: MeasurementSession, output_format: AudioFormat) -> ProtocolSignal:
    """Validate the setup, then enter PLAYBACK_CAPTURE for a user-started repeat."""
    protocol = build_session_protocol(session, output_format)
    if session.state is MeasurementState.REPEAT_MEASUREMENT:
        session.start_repeat_measurement()
    if session.state is not MeasurementState.PLAYBACK_CAPTURE:
        raise RuntimeError("session did not enter PLAYBACK_CAPTURE")
    return protocol
