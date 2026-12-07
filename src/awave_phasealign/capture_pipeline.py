"""Single-capture executor joining the audio backend to the measurement session.

The executor is deliberately UI-free. It rejects stream-integrity failures
before analysis and commits only a fully analyzed capture to the session.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import queue
import threading
import time

import numpy as np

from .audio_backend import AudioBackend, AudioDevice, AudioFormat, AudioBlock
from .session import LinearityCaptureEvidence, MeasurementSession
from .group_session import GroupCaptureEvidence, GroupLevelCalibrationEvidence, GroupMeasurementSession
from .signal_protocol import ProtocolSignal, CaptureAnalysis, analyze_capture
from .stream_monitor import CaptureStreamMonitor, StreamIntegrityReport, StreamMonitorConfig
from .workflow import MeasurementState
from .session_logging import logged_operation
from .quality_gate import evaluate_capture_quality
from .microphone_calibration import MicrophoneCalibration


class CapturePipelineError(RuntimeError):
    """A capture could not safely produce an analysis or session record."""

    def __init__(self, message: str, *, integrity: StreamIntegrityReport | None = None):
        super().__init__(message)
        self.integrity = integrity


class CaptureCancelledError(CapturePipelineError):
    """The user cancelled an in-progress measurement; no repeat is committed."""


@dataclass(frozen=True)
class CapturePipelineResult:
    analysis: CaptureAnalysis
    integrity: StreamIntegrityReport
    context_fingerprint: str
    input_channel: int
    linearity_evidence: LinearityCaptureEvidence


@logged_operation('individual_audio_capture')
def execute_protocol_capture(
    backend: AudioBackend,
    *,
    input_device: AudioDevice,
    output_device: AudioDevice,
    input_format: AudioFormat,
    output_format: AudioFormat,
    protocol: ProtocolSignal,
    session: MeasurementSession,
    context_fingerprint: str,
    input_channel: int | None = None,
    read_timeout_s: float = 1.0,
    total_timeout_s: float | None = None,
    capture_tail_s: float = 0.150,
    cancel_event: threading.Event | None = None,
    commit_to_session: bool = True,
    session_logger=None,
    microphone_calibration: MicrophoneCalibration | None = None,
) -> CapturePipelineResult:
    """Capture one exact protocol playback and commit it to an active session.

    Capture starts before playback so the pre-roll and first timing marker are
    retained. Multi-channel microphone endpoints require an explicit channel;
    unknown channels are never averaged together.
    """
    if session.state is not MeasurementState.PLAYBACK_CAPTURE:
        raise RuntimeError("measurement session must be in PLAYBACK_CAPTURE")
    session.validate_guided_routing()
    protocol.validate()
    if cancel_event is not None and not isinstance(cancel_event, threading.Event):
        raise TypeError("cancel_event must be a threading.Event when supplied")
    if not isinstance(context_fingerprint, str) or not context_fingerprint.strip():
        raise ValueError("context_fingerprint must be a non-empty string")
    if context_fingerprint != session.context_fingerprint:
        raise ValueError("capture context does not match the measurement session")
    if session.selected_level_dbfs is None:
        raise RuntimeError("a successful fixed-level calibration is required")
    if session.microphone_calibration_fingerprint is not None:
        if not isinstance(microphone_calibration, MicrophoneCalibration):
            raise RuntimeError("the session requires its selected microphone calibration file")
        if microphone_calibration.fingerprint != session.microphone_calibration_fingerprint:
            raise ValueError("loaded microphone calibration does not match the session fingerprint")
        provenance = session.microphone_calibration_provenance
        if (microphone_calibration.orientation_deg != provenance["orientation_deg"]
                or microphone_calibration.source_sha256 != provenance["source_sha256"]):
            raise ValueError("microphone calibration provenance differs from the prepared session")
    elif microphone_calibration is not None:
        raise ValueError("microphone calibration was supplied but this session was not prepared with it")
    input_format.validate(max_channels=input_device.max_input_channels)
    output_format.validate(max_channels=output_device.max_output_channels, allow_integer=False)
    if protocol.sweep_channel not in {"left", "right", "both"}:
        raise ValueError("protocol sweep_channel must be left, right or both")
    if session.summation_context is not None:
        if session.sweep_channel is None or session.routing_fingerprint is None:
            if commit_to_session:
                raise ValueError("summation capture requires a session-bound confirmed emitter excitation route")
        elif protocol.sweep_channel != session.sweep_channel:
            raise ValueError("protocol sweep channel differs from the session-bound emitter excitation route")
    if not isinstance(commit_to_session, bool):
        raise TypeError("commit_to_session must be boolean")
    if protocol.sweep_channel == "both" and commit_to_session:
        raise ValueError("dual-channel group sweeps must use execute_group_protocol_capture")
    if output_format.sample_rate != protocol.sample_rate:
        raise ValueError("output rate must match protocol")
    if output_format.channels != 2 or output_format.dtype != "float32":
        raise ValueError("protocol playback requires a stereo float32 output format")
    if input_format.channels < 1:
        raise ValueError("microphone input must expose at least one channel")
    if input_channel is None:
        if input_format.channels != 1:
            raise ValueError("select one microphone input channel explicitly")
        input_channel = 0
    if (isinstance(input_channel, bool) or not isinstance(input_channel, int)
            or not 0 <= input_channel < input_format.channels):
        raise ValueError("input_channel is outside the selected microphone format")
    if (isinstance(read_timeout_s, bool) or not math.isfinite(read_timeout_s) or read_timeout_s <= 0):
        raise ValueError("read_timeout_s must be positive and finite")
    if isinstance(capture_tail_s, bool) or not math.isfinite(capture_tail_s) or capture_tail_s < 0.05:
        raise ValueError("capture_tail_s must be finite and at least 50 ms")
    playback_frames = int(np.asarray(protocol.stereo).shape[0])
    if playback_frames < 1 or np.asarray(protocol.stereo).shape != (playback_frames, 2):
        raise ValueError("protocol must contain a non-empty stereo signal")
    signal = np.asarray(protocol.stereo, dtype=np.float32)
    if not np.all(np.isfinite(signal)) or float(np.max(np.abs(signal))) >= 1.0:
        raise ValueError("protocol playback samples are invalid")
    sweep_indices = (0, 1) if protocol.sweep_channel == "both" else ((0,) if protocol.sweep_channel == "left" else (1,))
    sweep_start = protocol.sweep_start_sample
    sweep_end = sweep_start + protocol.sweep_length_samples
    if (sweep_start < 0 or protocol.sweep_length_samples < 1
            or sweep_end > playback_frames):
        raise ValueError("protocol sweep bounds are invalid")
    # For right-reference measurements the marker and sweep share channel R;
    # measure the calibrated sweep level only inside its exact sample window.
    sweep = signal[sweep_start:sweep_end, sweep_indices[0]]
    if protocol.sweep_channel == "both" and not np.array_equal(
        signal[sweep_start:sweep_end, 0], signal[sweep_start:sweep_end, 1]
    ):
        raise ValueError("stereo group sweep must use identical synchronized excitation on both channels")
    expected_peak = 10.0 ** (session.selected_level_dbfs / 20.0)
    for sweep_index in sweep_indices:
        sweep_peak = float(np.max(np.abs(signal[sweep_start:sweep_end, sweep_index])))
        if not math.isclose(sweep_peak, expected_peak, rel_tol=2e-4, abs_tol=1e-7):
            raise ValueError("protocol sweep level differs from the session's calibrated fixed level")

    # The right-CDT markers are a shared acoustic timing reference. Their
    # digital level belongs to the shared summation context, while the sweep
    # level is calibrated independently for each physical emitter.
    if session.summation_context is not None:
        marker_windows = (
            (protocol.marker_1_sample, protocol.marker_1_sample + protocol.marker_length_samples),
            (protocol.marker_2_sample, protocol.marker_2_sample + protocol.marker_length_samples),
        )
        marker_peaks = []
        for marker_start, marker_end in marker_windows:
            if marker_start < 0 or marker_end > playback_frames or marker_end <= marker_start:
                raise ValueError("protocol reference-marker bounds are invalid")
            marker_samples = signal[marker_start:marker_end, 1]
            marker_peaks.append(float(np.max(np.abs(marker_samples))))
        expected_marker_peak = 10.0 ** (
            session.summation_context.reference_marker_level_dbfs / 20.0
        )
        if any(not math.isclose(
            peak, expected_marker_peak, rel_tol=2e-4, abs_tol=1e-7
        ) for peak in marker_peaks):
            raise ValueError(
                "protocol right-CDT marker level differs from the shared summation context"
            )

    # Keep a tail after nominal playback so independent ADC/DAC clocks cannot
    # truncate the second timing marker at the capture boundary.
    expected_capture_frames = int(round(
        playback_frames * input_format.sample_rate / output_format.sample_rate
        + capture_tail_s * input_format.sample_rate
    ))
    timeout = total_timeout_s
    if timeout is None:
        timeout = playback_frames / output_format.sample_rate * 2.0 + 10.0
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("total_timeout_s must be positive and finite")

    if session_logger is not None:
        session_logger.event(
            "capture_preflight_passed",
            speaker_id=session.speaker_id,
            input_device={"name": input_device.name, "host_api": input_device.host_api,
                          "device_index": input_device.device_index, "host_api_index": input_device.host_api_index},
            output_device={"name": output_device.name, "host_api": output_device.host_api,
                           "device_index": output_device.device_index, "host_api_index": output_device.host_api_index},
            input_format={"sample_rate": input_format.sample_rate, "channels": input_format.channels,
                          "dtype": input_format.dtype, "exclusive": input_format.exclusive},
            output_format={"sample_rate": output_format.sample_rate, "channels": output_format.channels,
                           "dtype": output_format.dtype, "exclusive": output_format.exclusive},
            input_channel=input_channel, sweep_channel=protocol.sweep_channel,
            playback_frames=playback_frames, expected_capture_frames=expected_capture_frames,
            calibrated_sweep_level_dbfs=session.selected_level_dbfs,
        )

    monitor = CaptureStreamMonitor(StreamMonitorConfig(
        sample_rate=input_format.sample_rate,
        expected_frames=expected_capture_frames,
        max_timestamp_error_samples=2.0,
        max_clipping_fraction=0.0,
    ))
    capture = None
    playback = None
    blocks: list[np.ndarray] = []
    captured_frames = 0
    integrity: StreamIntegrityReport | None = None
    started = None
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise CaptureCancelledError("measurement cancelled before audio streams were opened")
        # Open both streams before starting the clocked sequence. Opening the
        # output after capture starts would consume the capture tail and could
        # truncate the final marker on slow device initialization.
        capture = backend.open_input(input_device, input_format)
        if cancel_event is not None and cancel_event.is_set():
            raise CaptureCancelledError("measurement cancelled while opening the microphone")
        playback = backend.open_output(output_device, output_format, signal)
        if cancel_event is not None and cancel_event.is_set():
            raise CaptureCancelledError("measurement cancelled while opening the output device")
        capture.start()
        if cancel_event is not None and cancel_event.is_set():
            raise CaptureCancelledError("measurement cancelled before playback started")
        playback.start()
        started = time.monotonic()
        while captured_frames < expected_capture_frames:
            if cancel_event is not None and cancel_event.is_set():
                if playback is not None:
                    playback.stop()
                raise CaptureCancelledError("measurement cancelled by user")
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise CapturePipelineError("capture timed out before the complete protocol was recorded")
            try:
                read_wait = min(read_timeout_s, remaining)
                if cancel_event is not None:
                    read_wait = min(read_wait, 0.05)
                block = capture.read(timeout=read_wait)
            except (queue.Empty, TimeoutError):
                continue
            if cancel_event is not None and cancel_event.is_set():
                if playback is not None:
                    playback.stop()
                raise CaptureCancelledError("measurement cancelled by user")
            if not isinstance(block, AudioBlock):
                raise CapturePipelineError("audio backend returned an invalid capture block")
            samples = block.samples
            if samples.shape[1] != input_format.channels:
                raise CapturePipelineError("microphone channel count changed or differs from negotiated format")
            take = min(samples.shape[0], expected_capture_frames - captured_frames)
            if take <= 0:
                raise CapturePipelineError("audio backend returned an empty capture block")
            if take != samples.shape[0]:
                block = AudioBlock(
                    samples=samples[:take], adc_time_s=block.adc_time_s,
                    callback_time_s=block.callback_time_s,
                    input_overflow=block.input_overflow, status_text=block.status_text,
                )
            monitor.add_block(block)
            blocks.append(np.array(block.samples[:, input_channel], dtype=np.float32, copy=True))
            captured_frames += take
        playback_remaining = timeout - (time.monotonic() - started)
        if playback_remaining <= 0:
            raise CapturePipelineError("capture timed out while waiting for playback to drain")
        while True:
            if cancel_event is not None and cancel_event.is_set():
                playback.stop()
                raise CaptureCancelledError("measurement cancelled by user")
            playback_remaining = timeout - (time.monotonic() - started)
            if playback_remaining <= 0:
                raise CapturePipelineError("capture timed out while waiting for playback to drain")
            try:
                playback.wait(timeout=min(playback_remaining, 0.05 if cancel_event is not None else playback_remaining))
                break
            except TimeoutError:
                if cancel_event is None:
                    raise
                continue
        capture.stop()
        integrity = monitor.finalize(capture.diagnostics, playback.diagnostics)
        if session_logger is not None:
            session_logger.event(
                "capture_stream_integrity",
                accepted=integrity.accepted, reasons=integrity.reasons,
                block_count=integrity.block_count, total_frames=integrity.total_frames,
                duration_s=integrity.duration_s, peak=integrity.peak,
                clipping_fraction=integrity.clipping_fraction,
                nonfinite_sample_count=integrity.nonfinite_sample_count,
                max_timestamp_error_samples=integrity.max_timestamp_error_samples,
                max_callback_gap_s=integrity.max_callback_gap_s,
                input_overflows=integrity.input_overflows, dropped_blocks=integrity.dropped_blocks,
                output_underflows=integrity.output_underflows,
                playback_completed=integrity.playback_completed,
            )
        # Close hardware streams before expensive analysis and before the
        # session accepts this repeat. A close failure must not be hidden as a
        # successful measurement.
        playback.close()
        playback = None
        capture.close()
        capture = None
        if not integrity.accepted:
            raise CapturePipelineError(
                "audio stream integrity checks rejected the capture: " + "; ".join(integrity.reasons),
                integrity=integrity,
            )
        recording = np.concatenate(blocks).astype(np.float64, copy=False)
        if len(recording) != expected_capture_frames:
            raise CapturePipelineError("assembled recording length does not match the protocol")
        analysis = analyze_capture(
            recording, protocol, capture_sample_rate=input_format.sample_rate,
        )
        # Correct only the complex FRF. Raw PCM/deconvolution/IR remain intact
        # for acoustic arrival timing and independent forensic review.
        if microphone_calibration is not None and analysis.frf is not None:
            analysis = replace(analysis, frf=microphone_calibration.correct_response(analysis.frf))
        if session_logger is not None:
            session_logger.event(
                "capture_analysis_completed",
                quality_accepted=analysis.quality_report.accepted,
                quality_reasons=analysis.quality_report.reasons,
                clipping_fraction=analysis.quality_report.clipping_fraction,
                marker_1_peak=analysis.quality_report.marker_1_peak,
                marker_2_peak=analysis.quality_report.marker_2_peak,
                drift_ppm=analysis.quality_report.drift_ppm,
                frf_available=analysis.frf is not None,
                capture_sample_rate=input_format.sample_rate,
            )
        if commit_to_session:
            accepted = session.record_capture(
                analysis, context_fingerprint=context_fingerprint,
                protocol=protocol,
            )
        else:
            # Group captures bypass the individual session commit, not the
            # measurement-quality gate. Frequency-dependent SNR and usable FRF
            # coverage must still pass before evidence reaches GroupSession.
            accepted = analysis.capture_quality_ready
        if not accepted:
            gate_report = evaluate_capture_quality(analysis)
            details = []
            if gate_report.blockers:
                details.append("blockers: " + "; ".join(gate_report.blockers))
            if gate_report.warnings:
                details.append("warnings: " + "; ".join(gate_report.warnings))
            detail_text = " (" + " | ".join(details) + ")" if details else ""
            raise CapturePipelineError(
                "signal analysis did not pass the single-capture quality gates" + detail_text,
                integrity=integrity,
            )
        return CapturePipelineResult(
            analysis=analysis, integrity=integrity,
            context_fingerprint=context_fingerprint, input_channel=input_channel,
            linearity_evidence=LinearityCaptureEvidence(
                frf=analysis.frf,
                playback_level_dbfs=session.selected_level_dbfs,
                context_fingerprint=context_fingerprint,
                reference_path_fingerprint=(
                    session.summation_context.reference_path_fingerprint
                    if session.summation_context is not None else None
                ),
                sweep_channel=protocol.sweep_channel,
            ),
        )
    except Exception as exc:
        # Keep the workflow recoverable: a failed hardware/analysis attempt
        # consumes no repeat and cannot leave the session stuck in capture.
        if session.state is MeasurementState.PLAYBACK_CAPTURE:
            session.record_capture_failure(str(exc))
        if isinstance(exc, CapturePipelineError):
            raise
        raise CapturePipelineError(
            f"protocol capture failed: {type(exc).__name__}: {exc}", integrity=integrity,
        ) from exc
    finally:
        if playback is not None:
            try:
                playback.close()
            except Exception:
                pass
        if capture is not None:
            try:
                capture.close()
            except Exception:
                pass


@logged_operation('group_audio_capture')
def execute_group_protocol_capture(
    backend: AudioBackend,
    *,
    input_device: AudioDevice,
    output_device: AudioDevice,
    input_format: AudioFormat,
    output_format: AudioFormat,
    protocol: ProtocolSignal,
    group_session: GroupMeasurementSession,
    calibration: GroupLevelCalibrationEvidence,
    context_fingerprint: str,
    input_channel: int | None = None,
    read_timeout_s: float = 1.0,
    total_timeout_s: float | None = None,
    capture_tail_s: float = 0.150,
    cancel_event: threading.Event | None = None,
    session_logger=None,
    microphone_calibration: MicrophoneCalibration | None = None,
) -> CapturePipelineResult:
    """Acquire one group sweep and commit its evidence to a GroupMeasurementSession.

    A short-lived MeasurementSession supplies the already calibrated level and
    existing capture-state contract. The group FRF is never committed as if it
    belonged to one physical emitter.
    """
    if not isinstance(group_session, GroupMeasurementSession):
        raise TypeError("group_session must be a GroupMeasurementSession")
    group_session.validate_guided_routing()
    protocol.validate()
    if not isinstance(calibration, GroupLevelCalibrationEvidence):
        raise TypeError("calibration must be GroupLevelCalibrationEvidence")
    if calibration.context_fingerprint != context_fingerprint:
        raise ValueError("group calibration context differs from the requested capture context")
    if calibration.summation_context_fingerprint != group_session.summation_context.fingerprint():
        raise ValueError("group calibration belongs to a stale summation context")
    if calibration.active_emitter_indices != group_session.emitter_indices:
        raise ValueError("group calibration active-emitter set differs from the selected group")
    if calibration.sweep_channel != protocol.sweep_channel:
        raise ValueError("group calibration sweep channel differs from the capture protocol")
    if calibration.routing_fingerprint != group_session.routing_fingerprint:
        raise ValueError("group calibration routing differs from the user-confirmed group route")
    if protocol.sweep_channel != group_session.expected_sweep_channel:
        raise ValueError("protocol sweep channel does not match the selected group measurement contract")
    if not isinstance(context_fingerprint, str) or not context_fingerprint.strip():
        raise ValueError("context_fingerprint must be a non-empty group-capture identity")
    group_session.validate_capture_level(calibration.calibration.selected_level_dbfs)
    mic_identity = group_session.microphone_calibration_identity
    if mic_identity is None:
        if microphone_calibration is not None:
            raise ValueError("microphone calibration was supplied but individual group evidence has no calibration provenance")
        carrier_calibration_fields = {}
    else:
        if not isinstance(microphone_calibration, MicrophoneCalibration):
            raise RuntimeError("group measurement requires the microphone calibration used for its individual FRFs")
        if (
            microphone_calibration.fingerprint != mic_identity[0]
            or microphone_calibration.orientation_deg != mic_identity[1]
            or microphone_calibration.source_sha256 != mic_identity[2]
        ):
            raise ValueError("group microphone calibration differs from individual measurement provenance")
        carrier_calibration_fields = {
            "microphone_calibration_fingerprint": microphone_calibration.fingerprint,
            "microphone_calibration_orientation_deg": microphone_calibration.orientation_deg,
            "microphone_calibration_source_sha256": microphone_calibration.source_sha256,
            "microphone_calibration_source_name": microphone_calibration.source_name,
        }
    carrier = MeasurementSession(
        f"group:{group_session.group_name}",
        context_fingerprint=context_fingerprint,
        required_repeats=group_session.required_group_repeats,
        summation_context=group_session.summation_context,
        **carrier_calibration_fields,
    )
    carrier.routing_prepared()
    carrier.confirm_routing()
    carrier.level_calibration_finished(calibration.calibration)
    result = execute_protocol_capture(
        backend,
        input_device=input_device,
        output_device=output_device,
        input_format=input_format,
        output_format=output_format,
        protocol=protocol,
        session=carrier,
        context_fingerprint=context_fingerprint,
        input_channel=input_channel,
        read_timeout_s=read_timeout_s,
        total_timeout_s=total_timeout_s,
        capture_tail_s=capture_tail_s,
        cancel_event=cancel_event,
        commit_to_session=False,
        session_logger=session_logger,
        microphone_calibration=microphone_calibration,
    )
    if result.analysis.frf is None:
        raise CapturePipelineError("group capture produced no valid complex FRF", integrity=result.integrity)
    group_session.add_capture(GroupCaptureEvidence(
        response=result.analysis.frf,
        context_fingerprint=group_session.system_context_fingerprint,
        summation_context_fingerprint=group_session.summation_context.fingerprint(),
        reference_path_fingerprint=group_session.summation_context.reference_path_fingerprint,
        playback_level_dbfs=calibration.calibration.selected_level_dbfs,
        active_emitter_indices=group_session.emitter_indices,
        sweep_channel=protocol.sweep_channel,
        routing_fingerprint=group_session.routing_fingerprint,
        level_calibration=calibration,
        capture_context_fingerprint=context_fingerprint,
    ))
    return result
