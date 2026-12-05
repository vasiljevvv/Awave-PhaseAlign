"""High-level coordinator joining capture quality, repeatability and workflow gates."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .acoustic_crossover import AcousticCrossoverConfig
from .global_optimizer import A10D_EMITTER_CHANNEL_GROUPS
from .level_calibration import LevelCalibrationResult
from .quality import MeasurementSeries, RepeatabilityReport
from .signal_protocol import CaptureAnalysis, ComplexFrequencyResponse
from .summation_context import SummationMeasurementContext, frequency_grid_fingerprint
from .workflow import MeasurementState, MeasurementWorkflow


@dataclass(frozen=True)
class SessionRepeatabilityResult:
    """Series-level decision; a missing report means the series was not assessable."""

    report: RepeatabilityReport | None
    accepted: bool
    reasons: tuple[str, ...]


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
        self._summation_context = summation_context
        self._acoustic_crossover = acoustic_crossover
        self._context_fingerprint = context_fingerprint
        self._system_context_fingerprint = system_context_fingerprint
        self._channel_group = channel_group
        self._workflow = MeasurementWorkflow(
            speaker_id, required_repeats=required_repeats
        )
        self._series = MeasurementSeries(
            speaker_id, required_repeats=required_repeats
        )
        self._level_calibration: LevelCalibrationResult | None = None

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
    def context_fingerprint(self) -> str:
        """Fingerprint of the unchanged routing/device/calibration context."""
        return self._context_fingerprint

    @property
    def system_context_fingerprint(self) -> str | None:
        """Shared vehicle, microphone, reference-path and DSP context for cross-emitter alignment."""
        return self._system_context_fingerprint

    @property
    def channel_group(self) -> tuple[int, ...] | None:
        """Physical A10D output group measured by this session, if assigned."""
        return self._channel_group

    @property
    def responses(self) -> tuple[ComplexFrequencyResponse, ...]:
        """Read-only snapshot of accepted FRFs; callers cannot mutate the series."""
        return tuple(self._series.responses)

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
    def remaining_repeats(self) -> int:
        return self._series.remaining_repeats

    @property
    def completed_repeats(self) -> int:
        return self._workflow.completed_repeats

    def routing_prepared(self) -> None:
        self._workflow.routing_prepared()

    def confirm_routing(self) -> None:
        self._workflow.confirm_routing()

    def level_calibration_finished(self, result: LevelCalibrationResult) -> None:
        """Accept only a successful level-calibration result for this exact context."""
        if not isinstance(result, LevelCalibrationResult):
            raise TypeError("result must be a LevelCalibrationResult")
        if result.context_fingerprint != self._context_fingerprint:
            raise ValueError("level calibration context does not match the measurement session")
        if result.accepted:
            if self._summation_context is not None and not math.isclose(
                result.selected_level_dbfs if result.selected_level_dbfs is not None else float("nan"),
                self._summation_context.playback_level_dbfs,
                rel_tol=0.0, abs_tol=1e-6,
            ):
                raise ValueError("level calibration playback level does not match summation context playback_level_dbfs")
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

    def start_repeat_measurement(self) -> None:
        self._workflow.start_repeat_measurement()

    def record_capture(
        self, analysis: CaptureAnalysis, *, context_fingerprint: str
    ) -> bool:
        """Commit one analysis only when its unchanged measurement context matches."""
        if not isinstance(context_fingerprint, str) or not context_fingerprint.strip():
            raise ValueError("context_fingerprint must be a non-empty string")
        if context_fingerprint != self._context_fingerprint:
            raise ValueError("measurement context changed during the repeat series")
        if self.state is not MeasurementState.PLAYBACK_CAPTURE:
            raise RuntimeError("a capture can be recorded only in PLAYBACK_CAPTURE")
        if not isinstance(analysis, CaptureAnalysis):
            raise TypeError("analysis must be a CaptureAnalysis")
        ready = analysis.capture_quality_ready
        if not isinstance(ready, bool):
            raise TypeError("capture_quality_ready must be boolean")
        if ready:
            if not isinstance(analysis.frf, ComplexFrequencyResponse):
                raise ValueError("a ready capture must contain a valid complex FRF")
            if self._summation_context is not None:
                actual_grid_fingerprint = frequency_grid_fingerprint(analysis.frf.frequencies_hz)
                if actual_grid_fingerprint != self._summation_context.frequency_grid_fingerprint:
                    raise ValueError("capture frequency grid does not match summation context frequency_grid_fingerprint")
            if len(self._series.responses) != self._workflow.completed_repeats:
                raise RuntimeError("capture series and workflow repeat counters diverged")
            # Add first: if the frequency grid is incompatible, leave the
            # workflow in PLAYBACK_CAPTURE and do not consume a repeat.
            self._series.add(analysis.frf)

        self._workflow.capture_finished()
        self._workflow.quality_result(ready)
        if ready:
            self._workflow.analysis_finished(True)
        return ready

    def record_capture_failure(self, reason: str) -> None:
        """Move a failed I/O attempt to RETRY without consuming a repeat."""
        if self.state is not MeasurementState.PLAYBACK_CAPTURE:
            raise RuntimeError("capture failure can only be recorded during PLAYBACK_CAPTURE")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("failure reason must be a non-empty string")
        self._workflow.capture_finished()
        self._workflow.quality_result(False)

    def assess_series(self, **kwargs) -> SessionRepeatabilityResult:
        """Run the actual FRF repeatability calculation and feed its result to workflow."""
        if self.state is not MeasurementState.REPEATABILITY_CHECK:
            raise RuntimeError("series repeatability is not expected in this state")
        try:
            report = self._series.assess(**kwargs)
        except ValueError as exc:
            self._workflow.repeatability_result(False)
            return SessionRepeatabilityResult(None, False, (str(exc),))
        self._workflow.repeatability_result(report.accepted)
        return SessionRepeatabilityResult(report, report.accepted, report.reasons)

    def recommendation_presented(self) -> None:
        self._workflow.recommendation_presented()

    def confirm_manual_dsp_edit(self) -> None:
        self._workflow.confirm_manual_dsp_edit()

    def verification_result(self, passed: bool) -> None:
        self._workflow.verification_result(passed)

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
