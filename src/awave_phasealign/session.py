"""High-level coordinator joining capture quality, repeatability and workflow gates."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import math

import numpy as np

from .acoustic_crossover import AcousticCrossoverConfig
from .global_optimizer import A10D_EMITTER_CHANNEL_GROUPS
from .level_calibration import LevelCalibrationResult
from .quality import (
    FrequencyDependentSnrReport, IrTailReport, MeasurementSeries,
    RepeatabilityReport, SweepSnrReport, assess_repeatability,
)
from .quality_gate import evaluate_capture_quality
from .signal_protocol import CaptureAnalysis, ComplexFrequencyResponse, QualityReport
from .rew_ir_exchange import RewImpulseResponse, build_rew_impulse_response
from .summation_context import SummationMeasurementContext, frequency_grid_fingerprint
from .linearity import LinearityReport, compare_level_responses
from .workflow import MeasurementState, MeasurementWorkflow
from .guided_workflow import GuidedWorkflow
from .physical_delay import arrival_latency_from_capture


@dataclass(frozen=True)
class LinearityCaptureEvidence:
    """FRF snapshot plus immutable acquisition metadata emitted by capture."""

    frf: ComplexFrequencyResponse
    playback_level_dbfs: float
    context_fingerprint: str
    reference_path_fingerprint: str | None
    sweep_channel: str

    def __post_init__(self) -> None:
        if not isinstance(self.frf, ComplexFrequencyResponse):
            raise TypeError("frf must be a ComplexFrequencyResponse")
        if (isinstance(self.playback_level_dbfs, bool)
                or not isinstance(self.playback_level_dbfs, (int, float))
                or not math.isfinite(self.playback_level_dbfs)
                or self.playback_level_dbfs > 0):
            raise ValueError("playback_level_dbfs must be finite and non-positive")
        if not isinstance(self.context_fingerprint, str) or not self.context_fingerprint.strip():
            raise ValueError("context_fingerprint must be a non-empty fingerprint")
        if (self.reference_path_fingerprint is not None
                and (not isinstance(self.reference_path_fingerprint, str)
                     or not self.reference_path_fingerprint.strip())):
            raise ValueError("reference_path_fingerprint must be None or a non-empty fingerprint")
        if self.sweep_channel not in {"left", "right", "both"}:
            raise ValueError("sweep_channel must be left, right or both")
        source = self.frf
        arrays = (
            np.array(source.frequencies_hz, dtype=np.float64, copy=True),
            np.array(source.transfer, dtype=np.complex128, copy=True),
            np.array(source.magnitude_db, dtype=np.float64, copy=True),
            np.array(source.phase_deg, dtype=np.float64, copy=True),
            np.array(source.valid_bins, dtype=bool, copy=True),
        )
        if (arrays[0].ndim != 1 or len(arrays[0]) < 3
                or any(item.shape != arrays[0].shape for item in arrays[1:])
                or not np.all(np.isfinite(arrays[0]))
                or np.any(np.diff(arrays[0]) <= 0)
                or not math.isfinite(source.time_origin_samples)):
            raise ValueError("linearity capture FRF arrays or phase origin are invalid")
        for item in arrays:
            item.setflags(write=False)
        snapshot = ComplexFrequencyResponse(
            frequencies_hz=arrays[0], transfer=arrays[1], magnitude_db=arrays[2],
            phase_deg=arrays[3], time_origin_samples=float(source.time_origin_samples),
            valid_bins=arrays[4],
        )
        object.__setattr__(self, "frf", snapshot)


@dataclass(frozen=True)
class SessionLinearityValidation:
    """Auditable multi-level linearity gate bound to one acquisition context."""

    accepted: bool
    status: str
    context_fingerprint: str
    reference_path_fingerprint: str
    low_level_dbfs: float
    high_level_dbfs: float
    minimum_level_separation_db: float
    low_level_calibration: LevelCalibrationResult
    high_level_calibration: LevelCalibrationResult
    low_level_captures: tuple[LinearityCaptureEvidence, ...]
    high_level_captures: tuple[LinearityCaptureEvidence, ...]
    low_repeatability: RepeatabilityReport | None
    high_repeatability: RepeatabilityReport | None
    comparison: LinearityReport | None
    threshold_basis: str
    threshold_basis_fingerprint: str
    max_magnitude_delta_db: float
    max_phase_delta_deg: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class SessionRepeatabilityResult:
    """Series-level decision; a missing report means the series was not assessable."""

    report: RepeatabilityReport | None
    accepted: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class CaptureQualitySnapshot:
    """Compact immutable diagnostics retained for one capture attempt."""

    quality_report: QualityReport
    broadband_snr_report: SweepSnrReport | None
    ir_tail_report: IrTailReport | None
    frequency_snr_report: FrequencyDependentSnrReport | None
    capture_sample_rate_hz: int | None
    nominal_capture_to_playback_ratio: float
    accepted: bool
    arrival_ms: float | None
    arrival_error: str | None
    quality_gate_status: str = "rejected"
    quality_gate_blockers: tuple[str, ...] = ()
    quality_gate_warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.quality_report, QualityReport):
            raise TypeError("quality_report must be a QualityReport")
        if self.broadband_snr_report is not None and not isinstance(self.broadband_snr_report, SweepSnrReport):
            raise TypeError("broadband_snr_report must be SweepSnrReport or None")
        if self.ir_tail_report is not None and not isinstance(self.ir_tail_report, IrTailReport):
            raise TypeError("ir_tail_report must be IrTailReport or None")
        if self.frequency_snr_report is not None and not isinstance(self.frequency_snr_report, FrequencyDependentSnrReport):
            raise TypeError("frequency_snr_report must be FrequencyDependentSnrReport or None")
        if self.capture_sample_rate_hz is not None and (
            isinstance(self.capture_sample_rate_hz, bool)
            or not isinstance(self.capture_sample_rate_hz, int)
            or self.capture_sample_rate_hz < 8000
        ):
            raise ValueError("capture_sample_rate_hz must be None or an integer >= 8000")
        if (isinstance(self.nominal_capture_to_playback_ratio, bool)
                or not isinstance(self.nominal_capture_to_playback_ratio, (int, float))
                or not math.isfinite(self.nominal_capture_to_playback_ratio)
                or self.nominal_capture_to_playback_ratio <= 0):
            raise ValueError("nominal_capture_to_playback_ratio must be finite and positive")
        if not isinstance(self.accepted, bool):
            raise ValueError("accepted must be boolean")
        if self.quality_gate_status not in {"accepted", "limited", "rejected"}:
            raise ValueError("quality_gate_status must be accepted, limited or rejected")
        if self.accepted != (self.quality_gate_status != "rejected"):
            raise ValueError("quality gate status and accepted flag disagree")
        for field_name in ("quality_gate_blockers", "quality_gate_warnings"):
            values = getattr(self, field_name)
            if (not isinstance(values, tuple)
                    or any(not isinstance(item, str) or not item.strip() for item in values)):
                raise ValueError(f"{field_name} must be a tuple of non-empty strings")
        if self.accepted and self.quality_gate_blockers:
            raise ValueError("an accepted quality gate cannot contain blockers")
        if self.arrival_ms is not None and not math.isfinite(self.arrival_ms):
            raise ValueError("arrival_ms must be finite or None")
        if self.arrival_error is not None and not isinstance(self.arrival_error, str):
            raise TypeError("arrival_error must be a string or None")


class MeasurementSession:
    """Coordinate one unchanged-DSP measurement series for one physical emitter.

    This class deliberately receives completed CaptureAnalysis objects rather
    than performing audio I/O. Every capture must pass its single-capture gates
    before its FRF enters the series. A recommendation remains blocked until
    the actual repeatability report passes and the user confirms a manual DSP
    edit. It never writes to or controls the DSP.
    """

    def __init__(
        self, speaker_id: str, *, context_fingerprint: str,
        required_repeats: int = 3,
        system_context_fingerprint: str | None = None,
        channel_group: tuple[int, ...] | None = None,
        acoustic_crossover: AcousticCrossoverConfig | None = None,
        summation_context: SummationMeasurementContext | None = None,
        sweep_channel: str | None = None,
        routing_fingerprint: str | None = None,
        guided_workflow: GuidedWorkflow | None = None,
        routing_stage_id: str | None = None,
        microphone_calibration_fingerprint: str | None = None,
        microphone_calibration_orientation_deg: int | None = None,
        microphone_calibration_source_sha256: str | None = None,
        microphone_calibration_source_name: str | None = None,
        session_logger=None,
    ) -> None:
        if not isinstance(context_fingerprint, str) or not context_fingerprint.strip():
            raise ValueError("context_fingerprint must be a non-empty string")
        if (system_context_fingerprint is not None
                and (not isinstance(system_context_fingerprint, str)
                     or not system_context_fingerprint.strip())):
            raise ValueError("system_context_fingerprint must be a non-empty string when supplied")
        if channel_group is not None:
            if (not isinstance(channel_group, tuple)
                    or any(type(channel) is not int for channel in channel_group)
                    or channel_group not in A10D_EMITTER_CHANNEL_GROUPS):
                raise ValueError(
                    "channel_group must be one A10D physical group: (1,) through (6,) or (7, 8)"
                )
        if acoustic_crossover is not None and not isinstance(acoustic_crossover, AcousticCrossoverConfig):
            raise TypeError("acoustic_crossover must be an AcousticCrossoverConfig when supplied")
        if summation_context is not None and not isinstance(summation_context, SummationMeasurementContext):
            raise TypeError("summation_context must be a SummationMeasurementContext when supplied")
        if (summation_context is not None and system_context_fingerprint is not None
                and summation_context.system_context_fingerprint != system_context_fingerprint):
            raise ValueError("summation context system fingerprint does not match system_context_fingerprint")
        if sweep_channel is not None and sweep_channel not in {"left", "right"}:
            raise ValueError("individual sweep_channel must be left or right")
        if routing_fingerprint is not None and (
            not isinstance(routing_fingerprint, str) or not routing_fingerprint.strip()
        ):
            raise ValueError("routing_fingerprint must be a non-empty confirmed route identity")
        if (sweep_channel is None) != (routing_fingerprint is None):
            raise ValueError("sweep_channel and routing_fingerprint must be supplied together")
        if guided_workflow is not None and not isinstance(guided_workflow, GuidedWorkflow):
            raise TypeError("guided_workflow must be a GuidedWorkflow when supplied")
        if (guided_workflow is None) != (routing_stage_id is None):
            raise ValueError("guided_workflow and routing_stage_id must be supplied together")
        if routing_stage_id is not None and (
            not isinstance(routing_stage_id, str) or not routing_stage_id.strip()
        ):
            raise ValueError("routing_stage_id must be a non-empty stage identifier")
        self._summation_context = summation_context
        self._acoustic_crossover = acoustic_crossover
        self._context_fingerprint = context_fingerprint
        self._system_context_fingerprint = system_context_fingerprint
        self._channel_group = channel_group
        self._sweep_channel = sweep_channel
        self._routing_fingerprint = routing_fingerprint
        self._guided_workflow = guided_workflow
        calibration_identity = (
            microphone_calibration_fingerprint,
            microphone_calibration_orientation_deg,
            microphone_calibration_source_sha256,
            microphone_calibration_source_name,
        )
        if all(value is None for value in calibration_identity):
            self._microphone_calibration_identity = None
        else:
            if (not isinstance(microphone_calibration_fingerprint, str)
                    or len(microphone_calibration_fingerprint) != 64
                    or not isinstance(microphone_calibration_source_sha256, str)
                    or len(microphone_calibration_source_sha256) != 64
                    or type(microphone_calibration_orientation_deg) is not int
                    or microphone_calibration_orientation_deg not in {0, 90}
                    or not isinstance(microphone_calibration_source_name, str)
                    or not microphone_calibration_source_name.strip()):
                raise ValueError("microphone calibration provenance must be complete and valid")
            self._microphone_calibration_identity = {
                "fingerprint": microphone_calibration_fingerprint,
                "orientation_deg": microphone_calibration_orientation_deg,
                "source_sha256": microphone_calibration_source_sha256,
                "source_name": microphone_calibration_source_name,
            }
        if session_logger is not None and not callable(getattr(session_logger, 'event', None)):
            raise TypeError('session_logger must provide an event() method')
        self._session_logger = session_logger
        self._change_listeners = []
        self._routing_stage_id = routing_stage_id
        self._workflow = MeasurementWorkflow(
            speaker_id, required_repeats=required_repeats
        )
        self._series = MeasurementSeries(
            speaker_id, required_repeats=required_repeats
        )
        self._level_calibration: LevelCalibrationResult | None = None
        self._linearity_validation: SessionLinearityValidation | None = None
        self._repeatability_result: SessionRepeatabilityResult | None = None
        self._arrival_times_ms: list[float | None] = []
        self._capture_quality_history: list[CaptureQualitySnapshot] = []
        self._impulse_responses: list[RewImpulseResponse | None] = []
        if self._session_logger is not None:
            crossover = self._acoustic_crossover
            self._session_logger.event(
                'measurement_session_created', speaker_id=speaker_id,
                context_fingerprint=context_fingerprint,
                system_context_fingerprint=system_context_fingerprint,
                channel_group=channel_group, sweep_channel=sweep_channel,
                routing_fingerprint=routing_fingerprint,
                acoustic_crossover={
                    "hpf": None if crossover is None or crossover.hpf is None else {
                        "frequency_hz": crossover.hpf.frequency_hz,
                        "filter_type": crossover.hpf.filter_type,
                        "slope_db_oct": crossover.hpf.slope_db_oct,
                    },
                    "lpf": None if crossover is None or crossover.lpf is None else {
                        "frequency_hz": crossover.lpf.frequency_hz,
                        "filter_type": crossover.lpf.filter_type,
                        "slope_db_oct": crossover.lpf.slope_db_oct,
                    },
                    "fingerprint": None if crossover is None else crossover.fingerprint(),
                },
            )

    def set_session_logger(self, session_logger) -> None:
        """Attach or detach the structured logger used for subsequent session events."""
        if session_logger is not None and not callable(getattr(session_logger, "event", None)):
            raise TypeError("session_logger must provide an event() method")
        if session_logger is self._session_logger:
            return
        self._session_logger = session_logger
        if session_logger is not None:
            session_logger.event(
                "measurement_session_logger_attached",
                speaker_id=self.speaker_id,
                state=self.state.value,
                completed_repeats=self.completed_repeats,
            )

    def add_change_listener(self, listener) -> None:
        """Register a callback invoked after a durable session-state change."""
        if not callable(listener):
            raise TypeError("listener must be callable")
        if listener not in self._change_listeners:
            self._change_listeners.append(listener)

    def remove_change_listener(self, listener) -> None:
        """Remove a previously registered session change callback."""
        if listener in self._change_listeners:
            self._change_listeners.remove(listener)

    def _notify_change(self, event: str) -> None:
        for listener in tuple(self._change_listeners):
            listener(self, event)

    @property
    def summation_context(self) -> SummationMeasurementContext | None:
        """Immutable shared acquisition context used for system/summation validation."""
        return self._summation_context

    @property
    def acoustic_crossover(self) -> AcousticCrossoverConfig | None:
        """User-entered acoustic HPF/LPF baseline; None means not documented."""
        return self._acoustic_crossover

    @property
    def acoustic_crossover_fingerprint(self) -> str | None:
        """Stable identity of the declared acoustic crossover configuration."""
        if self._acoustic_crossover is None:
            return None
        return self._acoustic_crossover.fingerprint()

    @property
    def speaker_id(self) -> str:
        """Stable logical emitter identifier assigned when this session was created."""
        return self._workflow.speaker_id

    @property
    def state(self) -> MeasurementState:
        return self._workflow.state

    @property
    def routing_confirmed(self) -> bool:
        """Whether the user explicitly confirmed this session's physical routing."""
        return self._workflow.routing_confirmed

    @property
    def context_fingerprint(self) -> str:
        """Fingerprint of the unchanged routing/device/calibration context."""
        return self._context_fingerprint

    @property
    def microphone_calibration_fingerprint(self) -> str | None:
        """Fingerprint of the exact selected microphone calibration, if bound."""
        return None if self._microphone_calibration_identity is None else self._microphone_calibration_identity["fingerprint"]

    @property
    def microphone_calibration_provenance(self) -> dict | None:
        """Provenance for the calibration bound to this session."""
        return None if self._microphone_calibration_identity is None else dict(self._microphone_calibration_identity)

    @property
    def system_context_fingerprint(self) -> str | None:
        """Shared vehicle, microphone, reference-path and DSP context for cross-emitter alignment."""
        return self._system_context_fingerprint

    @property
    def channel_group(self) -> tuple[int, ...] | None:
        """Physical A10D output group measured by this session, if assigned."""
        return self._channel_group

    @property
    def sweep_channel(self) -> str | None:
        """Input channel that carried every individual sweep in this session."""
        return self._sweep_channel

    @property
    def routing_fingerprint(self) -> str | None:
        """User-confirmed identity of the physical input-to-emitter route."""
        return self._routing_fingerprint

    @property
    def responses(self) -> tuple[ComplexFrequencyResponse, ...]:
        """Read-only snapshot of accepted FRFs; callers cannot mutate the series."""
        return tuple(self._series.responses)

    @property
    def impulse_responses(self) -> tuple[RewImpulseResponse | None, ...]:
        """Timing-qualified deconvolved IRs aligned one-to-one with accepted repeats."""
        return tuple(self._impulse_responses)

    @property
    def arrival_times_ms(self) -> tuple[float | None, ...]:
        """Accepted-capture acoustic arrival latencies relative to the sweep origin."""
        return tuple(self._arrival_times_ms)

    @property
    def capture_quality_history(self) -> tuple[CaptureQualitySnapshot, ...]:
        """Per-attempt quality and SNR evidence; raw recordings are not retained."""
        return tuple(self._capture_quality_history)

    @property
    def repeatability_result(self) -> SessionRepeatabilityResult | None:
        """Actual repeatability result for the current unchanged-DSP series."""
        return self._repeatability_result

    @property
    def linearity_validation(self) -> SessionLinearityValidation | None:
        """Accepted multi-level linearity evidence for this exact acquisition context."""
        return self._linearity_validation

    @property
    def level_calibration(self) -> LevelCalibrationResult | None:
        """The exact fixed-level calibration result used by this session."""
        return self._level_calibration

    @property
    def selected_level_dbfs(self) -> float | None:
        """Selected digital peak level, available only after accepted calibration."""
        if self._level_calibration is None or not self._level_calibration.accepted:
            return None
        return self._level_calibration.selected_level_dbfs

    @property
    def required_repeats(self) -> int:
        """Number of accepted FRF captures required for this session."""
        return self._series.required_repeats

    @property
    def remaining_repeats(self) -> int:
        return self._series.remaining_repeats

    @property
    def completed_repeats(self) -> int:
        return self._workflow.completed_repeats

    def routing_prepared(self) -> None:
        self._workflow.routing_prepared()
        if self._session_logger is not None:
            self._session_logger.event(
                'routing_prepared', speaker_id=self.speaker_id,
                channel_group=self._channel_group, sweep_channel=self._sweep_channel,
                routing_fingerprint=self._routing_fingerprint,
                guided_stage_id=self._routing_stage_id,
            )
        self._notify_change("routing_prepared")

    def validate_guided_routing(self) -> None:
        """Reject capture if the acknowledged route has since been changed."""
        if self._guided_workflow is not None:
            self._guided_workflow.require_stage_confirmation(self._routing_stage_id)

    def confirm_routing(self) -> None:
        self.validate_guided_routing()
        self._workflow.confirm_routing()
        if self._session_logger is not None:
            self._session_logger.event('routing_confirmed', speaker_id=self.speaker_id,
                                       routing_fingerprint=self._routing_fingerprint,
                                       guided_stage_id=self._routing_stage_id)
        self._notify_change("routing_confirmed")

    def level_calibration_finished(self, result: LevelCalibrationResult) -> None:
        """Accept only a successful level-calibration result for this exact context."""
        self.validate_guided_routing()
        if not isinstance(result, LevelCalibrationResult):
            raise TypeError("result must be a LevelCalibrationResult")
        if result.context_fingerprint != self._context_fingerprint:
            raise ValueError("level calibration context does not match the measurement session")
        if result.accepted:
            if (result.selected_level_dbfs is None
                    or not math.isfinite(result.selected_level_dbfs)
                    or result.selected_level_dbfs > 0):
                raise ValueError("accepted level calibration must contain a finite non-positive digital level")
            if not result.reports or result.reasons:
                raise ValueError("accepted level calibration must contain probe evidence and no failure reasons")
            last_report = result.reports[-1]
            last_report.validate()
            if not math.isclose(
                last_report.playback_level_dbfs,
                result.selected_level_dbfs,
                abs_tol=1e-6,
            ):
                raise ValueError("selected level does not match the final calibration probe")
        self._workflow.level_calibration_finished(result.accepted)
        self._level_calibration = result
        if self._session_logger is not None:
            self._session_logger.event(
                'level_calibration_finished', speaker_id=self.speaker_id,
                accepted=result.accepted, selected_level_dbfs=result.selected_level_dbfs,
                reasons=result.reasons, report_count=len(result.reports),
                probes=[{
                    "playback_level_dbfs": item.playback_level_dbfs,
                    "captured_peak_dbfs": item.captured_peak_dbfs,
                    "signal_rms_dbfs": item.signal_rms_dbfs,
                    "noise_rms_dbfs": item.noise_rms_dbfs,
                    "snr_db": item.snr_db,
                    "clipping_fraction": item.clipping_fraction,
                    "stable": item.stable,
                } for item in result.reports],
            )
        self._notify_change("level_calibration_finished")

    def resume_capture_after_retry(self) -> None:
        """Resume a rejected attempt while preserving accepted FRFs and calibration."""
        self.validate_guided_routing()
        self._workflow.resume_capture_after_retry()
        if self._session_logger is not None:
            self._session_logger.event(
                "capture_retry_resumed", speaker_id=self.speaker_id,
                completed_repeats=self.completed_repeats,
                remaining_repeats=self.remaining_repeats,
            )
        self._notify_change("capture_retry_resumed")

    def start_repeat_measurement(self) -> None:
        self.validate_guided_routing()
        self._workflow.start_repeat_measurement()
        if self._session_logger is not None:
            self._session_logger.event('repeat_measurement_started', speaker_id=self.speaker_id,
                                       state=self.state.value)
        self._notify_change("repeat_measurement_started")

    def record_capture(
        self, analysis: CaptureAnalysis, *, context_fingerprint: str,
        protocol=None,
    ) -> bool:
        """Commit one analysis only when its unchanged measurement context matches."""
        self.validate_guided_routing()
        if not isinstance(context_fingerprint, str) or not context_fingerprint.strip():
            raise ValueError("context_fingerprint must be a non-empty string")
        if context_fingerprint != self._context_fingerprint:
            raise ValueError("measurement context changed during the repeat series")
        if self.state is not MeasurementState.PLAYBACK_CAPTURE:
            raise RuntimeError("a capture can be recorded only in PLAYBACK_CAPTURE")
        if not isinstance(analysis, CaptureAnalysis):
            raise TypeError("analysis must be a CaptureAnalysis")
        gate_report = evaluate_capture_quality(analysis)
        ready = gate_report.accepted
        arrival_ms = None
        arrival_error = None
        if ready:
            if not isinstance(analysis.frf, ComplexFrequencyResponse):
                raise ValueError("a ready capture must contain a valid complex FRF")
            if self._summation_context is not None:
                actual_grid_fingerprint = frequency_grid_fingerprint(analysis.frf.frequencies_hz)
                if actual_grid_fingerprint != self._summation_context.frequency_grid_fingerprint:
                    raise ValueError("capture frequency grid does not match summation context frequency_grid_fingerprint")
            if len(self._series.responses) != self._workflow.completed_repeats:
                raise RuntimeError("capture series and workflow repeat counters diverged")
            try:
                arrival_ms = arrival_latency_from_capture(analysis)
            except ValueError as exc:
                # A valid FRF can still be useful for EQ/repeatability while
                # lacking a defensible physical-arrival estimate. Keep that
                # distinction explicit; the seven-emitter delay stage will
                # refuse a series containing any missing arrival.
                arrival_error = str(exc)
            # Bind the deconvolved IR to the exact playback protocol and both
            # acoustic markers before consuming this repeat. Older/offline
            # callers may omit protocol; their IR slot remains explicitly empty.
            ir_capture = (
                build_rew_impulse_response(analysis, protocol)
                if protocol is not None and analysis.deconvolution is not None
                else None
            )
            # Add first: if the frequency grid or timing provenance is invalid,
            # leave the workflow in PLAYBACK_CAPTURE and do not consume a repeat.
            self._series.add(analysis.frf)
            self._arrival_times_ms.append(arrival_ms)
            self._impulse_responses.append(ir_capture)

        self._capture_quality_history.append(CaptureQualitySnapshot(
            quality_report=analysis.quality_report,
            broadband_snr_report=analysis.broadband_snr_report,
            ir_tail_report=analysis.ir_tail_report,
            frequency_snr_report=analysis.frequency_snr_report,
            capture_sample_rate_hz=analysis.capture_sample_rate_hz,
            nominal_capture_to_playback_ratio=analysis.nominal_capture_to_playback_ratio,
            accepted=ready,
            arrival_ms=arrival_ms,
            arrival_error=arrival_error,
            quality_gate_status=gate_report.status,
            quality_gate_blockers=gate_report.blockers,
            quality_gate_warnings=gate_report.warnings,
        ))
        self._linearity_validation = None
        self._repeatability_result = None
        self._workflow.capture_finished()
        self._workflow.quality_result(ready)
        if ready:
            self._workflow.analysis_finished(True)
        if self._session_logger is not None:
            self._session_logger.event(
                'capture_analysis_committed', speaker_id=self.speaker_id,
                accepted=ready, quality_gate_status=gate_report.status,
                quality_gate_blockers=gate_report.blockers,
                quality_gate_warnings=gate_report.warnings,
                capture_count=len(self._series.responses),
                acoustic_arrival_ms=arrival_ms, acoustic_arrival_error=arrival_error,
                state=self.state.value,
            )
        self._notify_change("capture_analysis_committed")
        return ready

    def record_capture_failure(self, reason: str) -> None:
        """Move a failed I/O attempt to RETRY without consuming a repeat."""
        if self.state is not MeasurementState.PLAYBACK_CAPTURE:
            raise RuntimeError("capture failure can only be recorded during PLAYBACK_CAPTURE")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("failure reason must be a non-empty string")
        self._workflow.capture_finished()
        self._workflow.quality_result(False)
        if self._session_logger is not None:
            self._session_logger.event('capture_failed', speaker_id=self.speaker_id, reason=reason)
        self._notify_change("capture_failed")

    def assess_series(self, **kwargs) -> SessionRepeatabilityResult:
        """Run the actual FRF repeatability calculation and feed its result to workflow."""
        if self.state is not MeasurementState.REPEATABILITY_CHECK:
            raise RuntimeError("series repeatability is not expected in this state")
        try:
            report = self._series.assess(**kwargs)
        except ValueError as exc:
            result = SessionRepeatabilityResult(None, False, (str(exc),))
            self._repeatability_result = result
            self._workflow.repeatability_result(False)
            if self._session_logger is not None:
                self._session_logger.event(
                    'repeatability_assessed', speaker_id=self.speaker_id,
                    accepted=False, reasons=result.reasons, measurement_count=len(self._series.responses),
                    status='inconclusive',
                )
            self._notify_change("repeatability_assessed")
            return result
        result = SessionRepeatabilityResult(report, report.accepted, report.reasons)
        self._repeatability_result = result
        self._workflow.repeatability_result(report.accepted)
        if self._session_logger is not None:
            self._session_logger.event('repeatability_assessed', speaker_id=self.speaker_id,
                                       accepted=report.accepted, reasons=report.reasons,
                                       measurement_count=report.measurement_count)
        self._notify_change("repeatability_assessed")
        return result

    def assess_linearity(
        self,
        low_level_captures: tuple[LinearityCaptureEvidence, ...],
        high_level_captures: tuple[LinearityCaptureEvidence, ...],
        *,
        low_level_calibration: LevelCalibrationResult,
        high_level_calibration: LevelCalibrationResult,
        low_level_dbfs: float,
        high_level_dbfs: float,
        minimum_level_separation_db: float,
        context_fingerprint: str,
        reference_path_fingerprint: str,
        threshold_basis: str,
        threshold_basis_fingerprint: str,
        max_magnitude_delta_db: float,
        max_phase_delta_deg: float,
        repeatability_min_relative_magnitude_db: float,
        repeatability_max_magnitude_std_p95_db: float,
        repeatability_max_phase_std_p95_deg: float,
        repeatability_max_phase_std_max_deg: float,
        repeatability_min_phase_consistency_p05: float,
        min_compared_bins: int = 12,
    ) -> SessionLinearityValidation:
        """Validate repeatability at each of two levels, then compare their mean FRFs.

        Every threshold is explicit and must have a traceable basis. This gate
        is independent of the normal measurement series and does not silently
        reuse arbitrary repeatability defaults.
        """
        if self._summation_context is None:
            raise ValueError("multi-level linearity requires a complete summation measurement context")
        if context_fingerprint != self._context_fingerprint:
            raise ValueError("linearity context does not match the measurement session")
        if reference_path_fingerprint != self._summation_context.reference_path_fingerprint:
            raise ValueError("linearity reference path does not match the summation measurement context")
        for name, value in (("low_level_dbfs", low_level_dbfs), ("high_level_dbfs", high_level_dbfs)):
            if isinstance(value, bool) or not math.isfinite(value) or value > 0:
                raise ValueError(f"{name} must be finite and non-positive")
        if not low_level_dbfs < high_level_dbfs:
            raise ValueError("low_level_dbfs must be lower than high_level_dbfs")
        if (isinstance(minimum_level_separation_db, bool)
                or not math.isfinite(minimum_level_separation_db)
                or minimum_level_separation_db <= 0):
            raise ValueError("minimum_level_separation_db must be positive and finite")
        if high_level_dbfs - low_level_dbfs < minimum_level_separation_db:
            raise ValueError("calibrated excitation levels do not meet the minimum separation")
        for label, calibration, declared_level in (
            ("low", low_level_calibration, low_level_dbfs),
            ("high", high_level_calibration, high_level_dbfs),
        ):
            if not isinstance(calibration, LevelCalibrationResult):
                raise TypeError(f"{label}_level_calibration must be a LevelCalibrationResult")
            if not calibration.accepted or calibration.reasons or not calibration.reports:
                raise ValueError(f"{label}-level calibration must be accepted and contain probe evidence")
            if calibration.context_fingerprint != self._context_fingerprint:
                raise ValueError(f"{label}-level calibration context does not match the measurement session")
            if calibration.selected_level_dbfs is None or not math.isclose(
                calibration.selected_level_dbfs, declared_level, rel_tol=0.0, abs_tol=1e-6
            ):
                raise ValueError(f"{label}-level calibration does not match the declared excitation level")
            calibration.reports[-1].validate()
            if not math.isclose(
                calibration.reports[-1].playback_level_dbfs,
                declared_level, rel_tol=0.0, abs_tol=1e-6
            ):
                raise ValueError(f"{label}-level probe evidence does not match the declared excitation level")
        if not isinstance(threshold_basis, str) or not threshold_basis.strip():
            raise ValueError("threshold_basis must explain the repeatability/uncertainty derivation")
        if not isinstance(threshold_basis_fingerprint, str) or not threshold_basis_fingerprint.strip():
            raise ValueError("threshold_basis_fingerprint must be non-empty")
        if len(low_level_captures) < 2 or len(high_level_captures) < 2:
            raise ValueError("at least two independent repeats are required at each excitation level")
        all_captures = tuple(low_level_captures) + tuple(high_level_captures)
        if any(not isinstance(item, LinearityCaptureEvidence) for item in all_captures):
            raise TypeError("all linearity observations must be LinearityCaptureEvidence objects emitted by capture")
        for label, captures, declared_level in (
            ("low", low_level_captures, low_level_dbfs),
            ("high", high_level_captures, high_level_dbfs),
        ):
            for capture in captures:
                if not isinstance(capture.frf, ComplexFrequencyResponse):
                    raise TypeError(f"{label}-level capture must contain a ComplexFrequencyResponse")
                if not math.isclose(capture.playback_level_dbfs, declared_level, rel_tol=0.0, abs_tol=1e-6):
                    raise ValueError(f"{label}-level captured sweep does not match its calibrated excitation level")
                if capture.context_fingerprint != self._context_fingerprint:
                    raise ValueError(f"{label}-level captured sweep context does not match the measurement session")
                if capture.reference_path_fingerprint != reference_path_fingerprint:
                    raise ValueError(f"{label}-level captured sweep reference path does not match")
                if capture.sweep_channel not in {"left", "right"}:
                    raise ValueError(f"{label}-level capture has an invalid sweep channel")
        sweep_channels = {capture.sweep_channel for capture in all_captures}
        if len(sweep_channels) != 1:
            raise ValueError("all linearity captures must use the same sweep channel")
        low_level_responses = tuple(item.frf for item in low_level_captures)
        high_level_responses = tuple(item.frf for item in high_level_captures)
        all_responses = tuple(item.frf for item in all_captures)
        if any(item.time_origin_samples != all_responses[0].time_origin_samples for item in all_responses):
            raise ValueError("all linearity observations must share one phase/time origin")

        repeatability_kwargs = dict(
            min_relative_magnitude_db=repeatability_min_relative_magnitude_db,
            max_magnitude_std_p95_db=repeatability_max_magnitude_std_p95_db,
            max_phase_std_p95_deg=repeatability_max_phase_std_p95_deg,
            max_phase_std_max_deg=repeatability_max_phase_std_max_deg,
            min_phase_consistency_p05=repeatability_min_phase_consistency_p05,
        )
        reasons = []
        try:
            low_repeatability = assess_repeatability(low_level_responses, **repeatability_kwargs)
        except ValueError as exc:
            low_repeatability = None
            reasons.append(f"low-level repeatability inconclusive: {exc}")
        try:
            high_repeatability = assess_repeatability(high_level_responses, **repeatability_kwargs)
        except ValueError as exc:
            high_repeatability = None
            reasons.append(f"high-level repeatability inconclusive: {exc}")
        comparison = None
        if low_repeatability is not None and high_repeatability is not None:
            low_mean = SimpleNamespace(
                frequencies_hz=low_repeatability.frequencies_hz,
                transfer=low_repeatability.mean_transfer,
                valid_bins=low_repeatability.valid_bins,
                time_origin_samples=all_responses[0].time_origin_samples,
            )
            high_mean = SimpleNamespace(
                frequencies_hz=high_repeatability.frequencies_hz,
                transfer=high_repeatability.mean_transfer,
                valid_bins=high_repeatability.valid_bins,
                time_origin_samples=all_responses[0].time_origin_samples,
            )
            comparison = compare_level_responses(
                low_mean, high_mean,
                low_context_fingerprint=context_fingerprint,
                high_context_fingerprint=context_fingerprint,
                low_reference_fingerprint=reference_path_fingerprint,
                high_reference_fingerprint=reference_path_fingerprint,
                max_magnitude_delta_db=max_magnitude_delta_db,
                max_phase_delta_deg=max_phase_delta_deg,
                min_compared_bins=min_compared_bins,
            )
            if not low_repeatability.accepted:
                reasons.extend(f"low-level repeatability: {item}" for item in low_repeatability.reasons)
            if not high_repeatability.accepted:
                reasons.extend(f"high-level repeatability: {item}" for item in high_repeatability.reasons)
            reasons.extend(comparison.reasons)
        insufficient_comparison_coverage = (
            comparison is not None and comparison.compared_bin_count < min_compared_bins
        )
        status = (
            "inconclusive"
            if comparison is None or insufficient_comparison_coverage
            else ("accepted" if not reasons else "rejected")
        )
        validation = SessionLinearityValidation(
            accepted=status == "accepted",
            status=status,
            context_fingerprint=context_fingerprint,
            reference_path_fingerprint=reference_path_fingerprint,
            low_level_dbfs=float(low_level_dbfs),
            high_level_dbfs=float(high_level_dbfs),
            minimum_level_separation_db=float(minimum_level_separation_db),
            low_level_calibration=low_level_calibration,
            high_level_calibration=high_level_calibration,
            low_level_captures=tuple(low_level_captures),
            high_level_captures=tuple(high_level_captures),
            low_repeatability=low_repeatability,
            high_repeatability=high_repeatability,
            comparison=comparison,
            threshold_basis=threshold_basis.strip(),
            threshold_basis_fingerprint=threshold_basis_fingerprint,
            max_magnitude_delta_db=float(max_magnitude_delta_db),
            max_phase_delta_deg=float(max_phase_delta_deg),
            reasons=tuple(reasons),
        )
        self._linearity_validation = validation
        if self._session_logger is not None:
            self._session_logger.event(
                'multi_level_linearity_assessed', speaker_id=self.speaker_id,
                accepted=validation.accepted, status=validation.status,
                low_level_dbfs=validation.low_level_dbfs,
                high_level_dbfs=validation.high_level_dbfs,
                compared_bin_count=None if validation.comparison is None else validation.comparison.compared_bin_count,
                reasons=validation.reasons,
                threshold_basis=validation.threshold_basis,
                threshold_basis_fingerprint=validation.threshold_basis_fingerprint,
            )
        self._notify_change("linearity_assessed")
        return validation

    def recommendation_presented(self) -> None:
        self._workflow.recommendation_presented()
        if self._session_logger is not None:
            self._session_logger.event('dsp_recommendation_presented', speaker_id=self.speaker_id)
        self._notify_change("recommendation_presented")

    def confirm_manual_dsp_edit(self) -> None:
        self._workflow.confirm_manual_dsp_edit()
        if self._session_logger is not None:
            self._session_logger.event('manual_dsp_edit_confirmed', speaker_id=self.speaker_id)
        self._notify_change("manual_dsp_edit_confirmed")

    def verification_result(self, passed: bool) -> None:
        self._workflow.verification_result(passed)
        if self._session_logger is not None:
            self._session_logger.event('verification_result', speaker_id=self.speaker_id, passed=passed)
        self._notify_change("verification_result")

    def restart_after_retry(
        self, *, context_fingerprint: str,
        system_context_fingerprint: str | None = None,
        summation_context: SummationMeasurementContext | None = None,
    ) -> None:
        """Start a new series; shared context must be re-attested explicitly."""
        if not isinstance(context_fingerprint, str) or not context_fingerprint.strip():
            raise ValueError("context_fingerprint must be a non-empty string")
        if (system_context_fingerprint is not None
                and (not isinstance(system_context_fingerprint, str)
                     or not system_context_fingerprint.strip())):
            raise ValueError("system_context_fingerprint must be a non-empty string when supplied")
        if summation_context is not None and not isinstance(summation_context, SummationMeasurementContext):
            raise TypeError("summation_context must be a SummationMeasurementContext when supplied")
        if (summation_context is not None and system_context_fingerprint is not None
                and summation_context.system_context_fingerprint != system_context_fingerprint):
            raise ValueError("summation context system fingerprint does not match system_context_fingerprint")
        if self._summation_context is not None and summation_context is None:
            raise ValueError("a new summation_context is required when restarting a context-bound session")
        self._workflow.restart_after_retry()
        if self._session_logger is not None:
            self._session_logger.event('measurement_session_restarted', speaker_id=self.speaker_id,
                                       new_context_fingerprint=context_fingerprint)
        self._context_fingerprint = context_fingerprint
        self._summation_context = summation_context
        # A retry may follow a changed mic position, reference path or DSP state.
        # Clear the shared fingerprint unless the caller explicitly re-attests it.
        self._system_context_fingerprint = system_context_fingerprint
        self._series = MeasurementSeries(
            self._workflow.speaker_id,
            required_repeats=self._workflow.required_repeats,
        )
        self._level_calibration = None
        self._linearity_validation = None
        self._repeatability_result = None
        self._capture_quality_history = []
        self._arrival_times_ms = []
        self._impulse_responses = []
        self._notify_change("measurement_session_restarted")
