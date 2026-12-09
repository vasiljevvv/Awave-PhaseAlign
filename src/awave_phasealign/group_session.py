"""Explicit group-measurement contract for post-alignment complex summation checks.

This module is deliberately independent of audio I/O. Capture orchestration must
produce the immutable evidence records defined here; the session only validates
their compatibility and computes the complex-domain diagnostic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .global_optimizer import A10D_EMITTER_CHANNEL_GROUPS
from .level_calibration import LevelCalibrationResult
from .quality import RepeatabilityReport, assess_repeatability
from .session import MeasurementSession, SessionLinearityValidation
from .workflow import MeasurementState
from .signal_protocol import ComplexFrequencyResponse
from .summation_context import (
    SummationMeasurementContext,
    frequency_grid_fingerprint,
    require_compatible_summation_contexts,
)
from .summation_diagnostics import A10D_SUMMATION_GROUPS, ComplexSummationDiagnostic, diagnose_complex_summation
from .guided_workflow import GuidedWorkflow


def _snapshot_response(response: ComplexFrequencyResponse) -> ComplexFrequencyResponse:
    if not isinstance(response, ComplexFrequencyResponse):
        raise TypeError("response must be a ComplexFrequencyResponse")
    def immutable(values, dtype):
        source = np.asarray(values, dtype=dtype)
        return np.frombuffer(source.tobytes(order="C"), dtype=np.dtype(dtype)).reshape(source.shape)

    arrays = (
        immutable(response.frequencies_hz, np.float64),
        immutable(response.transfer, np.complex128),
        immutable(response.magnitude_db, np.float64),
        immutable(response.phase_deg, np.float64),
        immutable(response.valid_bins, np.bool_),
    )
    if (arrays[0].ndim != 1 or len(arrays[0]) < 3
            or any(item.shape != arrays[0].shape for item in arrays[1:])
            or arrays[4].dtype != np.bool_
            or not np.all(np.isfinite(arrays[0]))
            or not np.all(np.isfinite(arrays[1].real) & np.isfinite(arrays[1].imag))
            or not np.all(np.isfinite(arrays[2][arrays[4]]))
            or not np.all(np.isfinite(arrays[3][arrays[4]]))
            or np.any(np.diff(arrays[0]) <= 0)
            or not np.isfinite(response.time_origin_samples)):
        raise ValueError("FRF arrays or phase origin are invalid")
    return ComplexFrequencyResponse(
        frequencies_hz=arrays[0], transfer=arrays[1], magnitude_db=arrays[2],
        phase_deg=arrays[3], time_origin_samples=float(response.time_origin_samples),
        valid_bins=arrays[4],
    )


@dataclass(frozen=True)
class EmitterExcitationRoute:
    """User-confirmed input and DSP route used to excite one physical emitter."""

    emitter_index: int
    input_channel: str
    routing_fingerprint: str

    def __post_init__(self) -> None:
        if type(self.emitter_index) is not int or not 0 <= self.emitter_index < 7:
            raise ValueError("route emitter_index must be from 0 through 6")
        if self.input_channel not in {"left", "right"}:
            raise ValueError("emitter input_channel must be left or right")
        if not isinstance(self.routing_fingerprint, str) or not self.routing_fingerprint.strip():
            raise ValueError("emitter route requires a confirmed routing fingerprint")


@dataclass(frozen=True)
class IndividualEmitterEvidence:
    """Post-correction individual FRF repeats and their accepted linearity gate."""

    emitter_index: int
    responses: tuple[ComplexFrequencyResponse, ...]
    context_fingerprint: str
    system_context_fingerprint: str
    summation_context_fingerprint: str
    reference_path_fingerprint: str
    playback_level_dbfs: float
    linearity_validation: SessionLinearityValidation
    repeatability_report: RepeatabilityReport
    routing_confirmed: bool
    excitation_route: EmitterExcitationRoute
    microphone_calibration_fingerprint: str | None = None
    microphone_calibration_orientation_deg: int | None = None
    microphone_calibration_source_sha256: str | None = None

    def __post_init__(self) -> None:
        if type(self.emitter_index) is not int or not 0 <= self.emitter_index < 7:
            raise ValueError("emitter_index must be an integer from 0 through 6")
        if not isinstance(self.responses, tuple) or len(self.responses) < 2:
            raise ValueError("at least two post-correction individual FRF repeats are required")
        if any(not isinstance(value, str) or not value.strip() for value in (
            self.context_fingerprint, self.system_context_fingerprint,
            self.summation_context_fingerprint, self.reference_path_fingerprint,
        )):
            raise ValueError("individual capture, system and reference fingerprints are required")
        if not np.isfinite(self.playback_level_dbfs) or self.playback_level_dbfs > 0:
            raise ValueError("individual playback level must be finite and non-positive")
        if (not isinstance(self.linearity_validation, SessionLinearityValidation)
                or not self.linearity_validation.accepted
                or self.linearity_validation.status != "accepted"):
            raise ValueError("individual emitter requires accepted multi-level linearity evidence")
        if (not isinstance(self.repeatability_report, RepeatabilityReport)
                or not self.repeatability_report.accepted
                or self.repeatability_report.measurement_count != len(self.responses)):
            raise ValueError("individual emitter requires an accepted repeatability report for every supplied repeat")
        if self.routing_confirmed is not True:
            raise ValueError("individual emitter routing must be explicitly confirmed")
        if (not isinstance(self.excitation_route, EmitterExcitationRoute)
                or self.excitation_route.emitter_index != self.emitter_index):
            raise ValueError("individual evidence requires its matching confirmed excitation route")
        if (self.linearity_validation.context_fingerprint != self.context_fingerprint
                or self.linearity_validation.reference_path_fingerprint != self.reference_path_fingerprint):
            raise ValueError("individual linearity evidence belongs to a different capture context")
        if not (self.linearity_validation.low_level_dbfs - 1e-6
                <= self.playback_level_dbfs
                <= self.linearity_validation.high_level_dbfs + 1e-6):
            raise ValueError("individual playback level lies outside its validated linear range")
        snapshots = tuple(_snapshot_response(item) for item in self.responses)
        reference_grid = snapshots[0].frequencies_hz
        if any(not np.array_equal(item.frequencies_hz, reference_grid) for item in snapshots[1:]):
            raise ValueError("individual repeats must use the exact same frequency grid")
        if any(item.time_origin_samples != snapshots[0].time_origin_samples for item in snapshots[1:]):
            raise ValueError("individual repeats must share the same phase time origin")
        if (self.repeatability_report.frequencies_hz.shape != reference_grid.shape
                or not np.array_equal(self.repeatability_report.frequencies_hz, reference_grid)
                or self.repeatability_report.mean_transfer.shape != reference_grid.shape
                or self.repeatability_report.valid_bins.shape != reference_grid.shape
                or self.repeatability_report.valid_bins.dtype != np.bool_):
            raise ValueError("individual repeatability report arrays use an incompatible frequency grid")
        calibration_identity = (
            self.microphone_calibration_fingerprint,
            self.microphone_calibration_orientation_deg,
            self.microphone_calibration_source_sha256,
        )
        if any(value is not None for value in calibration_identity):
            import re
            if (not isinstance(calibration_identity[0], str)
                    or not re.fullmatch(r"[0-9a-f]{64}", calibration_identity[0])
                    or type(calibration_identity[1]) is not int
                    or calibration_identity[1] not in {0, 90}
                    or not isinstance(calibration_identity[2], str)
                    or not re.fullmatch(r"[0-9a-f]{64}", calibration_identity[2])):
                raise ValueError("individual microphone calibration provenance must be complete and valid")
        object.__setattr__(self, "responses", snapshots)

    @classmethod
    def from_measurement_session(cls, session: MeasurementSession) -> "IndividualEmitterEvidence":
        """Build evidence from a post-correction session that passed all gates."""
        if not isinstance(session, MeasurementSession):
            raise TypeError("session must be a MeasurementSession")
        if session.state is not MeasurementState.RECOMMENDATION:
            raise ValueError("individual verification session must reach RECOMMENDATION")
        if not session.routing_confirmed:
            raise ValueError("individual verification routing must have explicit user confirmation")
        if session.channel_group not in A10D_EMITTER_CHANNEL_GROUPS:
            raise ValueError("session must identify one physical A10D emitter channel group")
        context = session.summation_context
        if context is None:
            raise ValueError("individual verification session requires a complete summation context")
        if (session.system_context_fingerprint is not None
                and session.system_context_fingerprint != context.system_context_fingerprint):
            raise ValueError("individual session system context conflicts with its summation context")
        linearity = session.linearity_validation
        if linearity is None or not linearity.accepted or linearity.status != "accepted":
            raise ValueError("individual verification session requires accepted multi-level linearity")
        repeatability = session.repeatability_result
        if repeatability is None or not repeatability.accepted or repeatability.report is None:
            raise ValueError("individual verification session requires an accepted repeatability report")
        if session.selected_level_dbfs is None:
            raise ValueError("individual verification session requires a fixed calibrated playback level")
        if session.sweep_channel is None or session.routing_fingerprint is None:
            raise ValueError("individual verification session must retain its confirmed excitation route")
        emitter_index = A10D_EMITTER_CHANNEL_GROUPS.index(session.channel_group)
        return cls(
            emitter_index=emitter_index,
            responses=session.responses,
            context_fingerprint=session.context_fingerprint,
            system_context_fingerprint=context.system_context_fingerprint,
            summation_context_fingerprint=context.fingerprint(),
            reference_path_fingerprint=context.reference_path_fingerprint,
            playback_level_dbfs=session.selected_level_dbfs,
            linearity_validation=linearity,
            repeatability_report=repeatability.report,
            routing_confirmed=True,
            excitation_route=EmitterExcitationRoute(
                emitter_index, session.sweep_channel, session.routing_fingerprint,
            ),
            microphone_calibration_fingerprint=session.microphone_calibration_fingerprint,
            microphone_calibration_orientation_deg=(
                session.microphone_calibration_provenance["orientation_deg"]
                if session.microphone_calibration_provenance is not None else None
            ),
            microphone_calibration_source_sha256=(
                session.microphone_calibration_provenance["source_sha256"]
                if session.microphone_calibration_provenance is not None else None
            ),
        )


@dataclass(frozen=True)
class GroupLevelCalibrationEvidence:
    """Fixed-level calibration acquired with the exact active group and routing."""

    calibration: LevelCalibrationResult
    context_fingerprint: str
    summation_context_fingerprint: str
    active_emitter_indices: tuple[int, ...]
    sweep_channel: str
    routing_fingerprint: str
    emitter_routes: tuple[EmitterExcitationRoute, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.calibration, LevelCalibrationResult) or not self.calibration.accepted:
            raise ValueError("group level calibration must be accepted")
        if (not isinstance(self.context_fingerprint, str) or not self.context_fingerprint.strip()
                or not isinstance(self.summation_context_fingerprint, str)
                or not self.summation_context_fingerprint.strip()):
            raise ValueError("group calibration context fingerprints are required")
        if self.calibration.context_fingerprint != self.context_fingerprint:
            raise ValueError("group calibration belongs to a different capture context")
        if (self.calibration.selected_level_dbfs is None
                or isinstance(self.calibration.selected_level_dbfs, bool)
                or not np.isfinite(self.calibration.selected_level_dbfs)
                or self.calibration.selected_level_dbfs > 0
                or not self.calibration.reports):
            raise ValueError("group calibration must retain a valid selected level and probe evidence")
        for report in self.calibration.reports:
            report.validate()
        if not np.isclose(
            self.calibration.reports[-1].playback_level_dbfs,
            self.calibration.selected_level_dbfs,
            rtol=0.0, atol=1e-6,
        ):
            raise ValueError("group calibration probe level differs from its selected playback level")
        if (not isinstance(self.active_emitter_indices, tuple)
                or len(self.active_emitter_indices) < 2
                or any(type(index) is not int or not 0 <= index < 7 for index in self.active_emitter_indices)
                or len(set(self.active_emitter_indices)) != len(self.active_emitter_indices)):
            raise ValueError("group calibration must name a valid unique active-emitter set")
        if not isinstance(self.sweep_channel, str) or self.sweep_channel not in {"left", "right", "both"}:
            raise ValueError("group calibration sweep channel must be left, right or both")
        if not isinstance(self.routing_fingerprint, str) or not self.routing_fingerprint.strip():
            raise ValueError("group calibration requires a confirmed routing fingerprint")
        if (not isinstance(self.emitter_routes, tuple)
                or tuple(route.emitter_index for route in self.emitter_routes
                         if isinstance(route, EmitterExcitationRoute)) != self.active_emitter_indices
                or len(self.emitter_routes) != len(self.active_emitter_indices)):
            raise ValueError("group calibration requires one ordered excitation route per active emitter")
        expected_inputs = (
            {"left", "right"} if self.sweep_channel == "both"
            else {self.sweep_channel}
        )
        if any(route.input_channel not in expected_inputs for route in self.emitter_routes):
            raise ValueError("emitter excitation route input does not match the group sweep channel")


@dataclass(frozen=True)
class GroupCaptureEvidence:
    """One simultaneous group FRF and the exact confirmed excitation/routing metadata."""

    response: ComplexFrequencyResponse
    context_fingerprint: str
    summation_context_fingerprint: str
    reference_path_fingerprint: str
    playback_level_dbfs: float
    active_emitter_indices: tuple[int, ...]
    sweep_channel: str
    routing_fingerprint: str
    level_calibration: GroupLevelCalibrationEvidence
    capture_context_fingerprint: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "response", _snapshot_response(self.response))
        if any(not isinstance(value, str) or not value.strip() for value in (
            self.context_fingerprint, self.summation_context_fingerprint,
            self.reference_path_fingerprint,
        )):
            raise ValueError("group capture context and reference fingerprints are required")
        if (isinstance(self.playback_level_dbfs, bool)
                or not isinstance(self.playback_level_dbfs, (int, float))
                or not np.isfinite(self.playback_level_dbfs)
                or self.playback_level_dbfs > 0):
            raise ValueError("group playback level must be finite and non-positive")
        if not isinstance(self.sweep_channel, str) or self.sweep_channel not in {"left", "right", "both"}:
            raise ValueError("sweep_channel must be left, right or both")
        if not isinstance(self.routing_fingerprint, str) or not self.routing_fingerprint.strip():
            raise ValueError("routing_fingerprint must be a non-empty confirmed routing identity")
        if (not isinstance(self.active_emitter_indices, tuple)
                or not self.active_emitter_indices
                or any(type(index) is not int or not 0 <= index < 7 for index in self.active_emitter_indices)
                or len(set(self.active_emitter_indices)) != len(self.active_emitter_indices)):
            raise ValueError("active_emitter_indices must be a non-empty tuple of unique physical indices")
        if not isinstance(self.level_calibration, GroupLevelCalibrationEvidence):
            raise TypeError("group capture must retain its accepted level-calibration evidence")
        calibration = self.level_calibration
        if (
            not isinstance(self.capture_context_fingerprint, str)
            or not self.capture_context_fingerprint.strip()
            or calibration.context_fingerprint != self.capture_context_fingerprint
            or calibration.summation_context_fingerprint != self.summation_context_fingerprint
            or calibration.active_emitter_indices != self.active_emitter_indices
            or calibration.sweep_channel != self.sweep_channel
            or calibration.routing_fingerprint != self.routing_fingerprint
            or not np.isclose(calibration.calibration.selected_level_dbfs, self.playback_level_dbfs, rtol=0.0, atol=1e-6)
        ):
            raise ValueError("group capture does not match its retained level-calibration evidence")


@dataclass(frozen=True)
class GroupMeasurementResult:
    group_name: str
    diagnostic: ComplexSummationDiagnostic | None
    group_repeatability_report: RepeatabilityReport | None
    group_repeat_count: int
    group_playback_level_dbfs: float
    routing_fingerprint: str
    status: str = "diagnostic_available"
    level_calibrations: tuple[GroupLevelCalibrationEvidence, ...] = ()
    route_mismatched_emitters: tuple[int, ...] = ()


class GroupMeasurementSession:
    """Validate repeated group captures against post-correction individual FRFs.

    The class does not decide whether a residual is acceptable. The diagnostic
    is descriptive and exposes complex-sum disagreement without inventing a
    production pass/fail threshold.
    """

    _EXPECTED_SWEEP = {
        "cdt_stereo": "both",
        "front_midbass_stereo": "left",
        "rear_midbass_stereo": "left",
        "subwoofer_plus_front_midbass": "left",
        "front_midbass_plus_cdt": "both",
    }

    def __init__(
        self,
        group_name: str,
        *,
        individual_evidence: Mapping[int, IndividualEmitterEvidence],
        individual_context: SummationMeasurementContext,
        group_context: SummationMeasurementContext,
        routing_fingerprint: str,
        required_group_repeats: int = 2,
        routing_confirmed: bool = False,
        guided_workflow: GuidedWorkflow | None = None,
        routing_stage_id: str | None = None,
        session_logger=None,
    ) -> None:
        definitions = {name: tuple(indices) for name, indices in A10D_SUMMATION_GROUPS}
        if group_name not in definitions:
            raise ValueError("group_name must identify a supported A10D summation group")
        self.group_name = group_name
        self.emitter_indices = definitions[group_name]
        self.expected_sweep_channel = self._EXPECTED_SWEEP[group_name]
        self._individual_context = individual_context
        self._group_context = group_context
        require_compatible_summation_contexts(individual_context, group_context)
        if not isinstance(individual_evidence, Mapping):
            raise TypeError("individual_evidence must be a mapping keyed by physical emitter index")
        if not isinstance(routing_confirmed, bool) or not routing_confirmed:
            raise ValueError("group routing must be explicitly confirmed before measurement")
        if guided_workflow is not None and not isinstance(guided_workflow, GuidedWorkflow):
            raise TypeError("guided_workflow must be a GuidedWorkflow when supplied")
        if (guided_workflow is None) != (routing_stage_id is None):
            raise ValueError("guided_workflow and routing_stage_id must be supplied together")
        if routing_stage_id is not None and (
            not isinstance(routing_stage_id, str) or not routing_stage_id.strip()
        ):
            raise ValueError("routing_stage_id must be a non-empty stage identifier")
        if guided_workflow is not None:
            guided_workflow.require_stage_confirmation(routing_stage_id)
        if not isinstance(routing_fingerprint, str) or not routing_fingerprint.strip():
            raise ValueError("routing_fingerprint must identify the user-confirmed group routing")
        if (isinstance(required_group_repeats, bool) or not isinstance(required_group_repeats, int)
                or required_group_repeats < 2):
            raise ValueError("required_group_repeats must be an integer of at least two")
        if set(individual_evidence) != set(self.emitter_indices):
            raise ValueError("individual_evidence must contain exactly the emitters in this group")
        self._individual: dict[int, IndividualEmitterEvidence] = {}
        for index in self.emitter_indices:
            evidence = individual_evidence[index]
            if not isinstance(evidence, IndividualEmitterEvidence) or evidence.emitter_index != index:
                raise TypeError("individual evidence keys must match their physical emitter indices")
            if evidence.summation_context_fingerprint != individual_context.fingerprint():
                raise ValueError("individual emitter summation context is stale")
            if evidence.reference_path_fingerprint != individual_context.reference_path_fingerprint:
                raise ValueError("individual emitter reference path differs from the shared context")
            if evidence.system_context_fingerprint != individual_context.system_context_fingerprint:
                raise ValueError("individual emitter system context does not match the shared system identity")
            if frequency_grid_fingerprint(evidence.responses[0].frequencies_hz) != individual_context.frequency_grid_fingerprint:
                raise ValueError("individual emitter frequency grid differs from the shared context")
            if self._individual and evidence.responses[0].time_origin_samples != next(iter(self._individual.values())).responses[0].time_origin_samples:
                raise ValueError("individual emitters must share the same acoustic reference time origin")
            self._individual[index] = evidence
        calibration_identities = {
            (
                item.microphone_calibration_fingerprint,
                item.microphone_calibration_orientation_deg,
                item.microphone_calibration_source_sha256,
            )
            for item in self._individual.values()
        }
        if len(calibration_identities) != 1:
            raise ValueError("individual emitters must use one identical microphone calibration provenance")
        self.microphone_calibration_identity = next(iter(calibration_identities))
        if self.microphone_calibration_identity[0] is None:
            self.microphone_calibration_identity = None
        self.routing_fingerprint = routing_fingerprint
        self.routing_confirmed = routing_confirmed
        self.guided_workflow = guided_workflow
        self.routing_stage_id = routing_stage_id
        if session_logger is not None and not callable(getattr(session_logger, 'event', None)):
            raise TypeError('session_logger must provide an event() method')
        self._session_logger = session_logger
        self.required_group_repeats = required_group_repeats
        self._captures: list[GroupCaptureEvidence] = []
        if self._session_logger is not None:
            self._session_logger.event('group_measurement_session_created', group_name=group_name,
                                       emitter_indices=self.emitter_indices,
                                       routing_fingerprint=routing_fingerprint)

    def validate_guided_routing(self) -> None:
        """Reject group capture if its acknowledged DSP route has since changed."""
        if self.guided_workflow is not None:
            self.guided_workflow.require_stage_confirmation(self.routing_stage_id)

    @property
    def summation_context(self) -> SummationMeasurementContext:
        return self._group_context

    @property
    def individual_evidence(self) -> Mapping[int, IndividualEmitterEvidence]:
        """Read-only-by-copy snapshot of the verified individual evidence used by this group."""
        return dict(self._individual)

    @property
    def system_context_fingerprint(self) -> str:
        return self._group_context.system_context_fingerprint

    def validate_capture_level(self, playback_level_dbfs: float) -> None:
        """Preflight a proposed group sweep level before any audio is played."""
        self.validate_guided_routing()
        if (isinstance(playback_level_dbfs, bool)
                or not isinstance(playback_level_dbfs, (int, float))
                or not np.isfinite(playback_level_dbfs)
                or playback_level_dbfs > 0):
            raise ValueError("group playback level must be finite and non-positive")
        if self._captures and not np.isclose(
            self._captures[0].playback_level_dbfs, playback_level_dbfs,
            rtol=0.0, atol=1e-6,
        ):
            raise ValueError("group repeats must use the same fixed playback level")
        for index in self.emitter_indices:
            validation = self._individual[index].linearity_validation
            if not (validation.low_level_dbfs - 1e-6
                    <= playback_level_dbfs
                    <= validation.high_level_dbfs + 1e-6):
                raise ValueError(
                    f"group playback level is outside emitter {index}'s validated linear range"
                )

    @property
    def remaining_repeats(self) -> int:
        return self.required_group_repeats - len(self._captures)

    def add_capture(self, evidence: GroupCaptureEvidence) -> None:
        self.validate_guided_routing()
        if len(self._captures) >= self.required_group_repeats:
            raise RuntimeError("group measurement series is already complete")
        if not isinstance(evidence, GroupCaptureEvidence):
            raise TypeError("evidence must be a GroupCaptureEvidence")
        if evidence.context_fingerprint != self._group_context.system_context_fingerprint:
            raise ValueError("group capture context differs from the shared system identity")
        if evidence.summation_context_fingerprint != self._group_context.fingerprint():
            raise ValueError("group capture summation context is stale")
        if frequency_grid_fingerprint(evidence.response.frequencies_hz) != self._group_context.frequency_grid_fingerprint:
            raise ValueError("group capture frequency grid differs from the shared context")
        if self._individual and evidence.response.time_origin_samples != next(iter(self._individual.values())).responses[0].time_origin_samples:
            raise ValueError("group capture phase origin differs from the individual acoustic reference")
        if evidence.reference_path_fingerprint != self._group_context.reference_path_fingerprint:
            raise ValueError("group capture reference path differs from the shared context")
        if evidence.active_emitter_indices != self.emitter_indices:
            raise ValueError("active emitter set does not match the selected group")
        if evidence.sweep_channel != self.expected_sweep_channel:
            raise ValueError("sweep channel does not match the physical group routing contract")
        if evidence.routing_fingerprint != self.routing_fingerprint:
            raise ValueError("group capture routing differs from the user-confirmed routing")
        self.validate_capture_level(evidence.playback_level_dbfs)
        reference = self._captures[0].response if self._captures else None
        if reference is not None:
            if evidence.capture_context_fingerprint != self._captures[0].capture_context_fingerprint:
                raise ValueError("group repeats must share the same calibrated capture context")
            if evidence.level_calibration.emitter_routes != self._captures[0].level_calibration.emitter_routes:
                raise ValueError("group repeats must preserve every emitter excitation route")
            if not np.isclose(self._captures[0].playback_level_dbfs, evidence.playback_level_dbfs, rtol=0.0, atol=1e-6):
                raise ValueError("group repeats must use the same fixed playback level")
            if (not np.array_equal(reference.frequencies_hz, evidence.response.frequencies_hz)
                    or reference.time_origin_samples != evidence.response.time_origin_samples):
                raise ValueError("group repeats must share the exact frequency grid and phase time origin")
        self._captures.append(evidence)
        if self._session_logger is not None:
            self._session_logger.event(
                'group_capture_committed', group_name=self.group_name,
                capture_count=len(self._captures),
                playback_level_dbfs=evidence.playback_level_dbfs,
                active_emitter_indices=evidence.active_emitter_indices,
                sweep_channel=evidence.sweep_channel,
                routing_fingerprint=evidence.routing_fingerprint,
                capture_context_fingerprint=evidence.capture_context_fingerprint,
                emitter_routes=[{
                    "emitter_index": route.emitter_index,
                    "input_channel": route.input_channel,
                    "routing_fingerprint": route.routing_fingerprint,
                } for route in evidence.level_calibration.emitter_routes],
            )

    def assess(self) -> GroupMeasurementResult:
        if len(self._captures) != self.required_group_repeats:
            raise RuntimeError("all required simultaneous group repeats must be completed before assessment")
        frequency = self._captures[0].response.frequencies_hz
        individual = np.zeros((7, len(frequency)), dtype=np.complex128)
        individual_masks = np.zeros((7, len(frequency)), dtype=bool)
        for index, evidence in self._individual.items():
            report = evidence.repeatability_report
            individual[index] = np.asarray(report.mean_transfer, dtype=np.complex128)
            individual_masks[index] = np.asarray(report.valid_bins, dtype=bool)
        group_responses = [item.response for item in self._captures]
        try:
            group_repeatability = assess_repeatability(group_responses)
        except ValueError:
            group_repeatability = None
        levels = [item.playback_level_dbfs for item in self._captures]
        if any(not np.isclose(level, levels[0], rtol=0.0, atol=1e-6) for level in levels[1:]):
            raise ValueError("all group repeats must use the same fixed playback level")
        if group_repeatability is None or not group_repeatability.accepted:
            result = GroupMeasurementResult(
                group_name=self.group_name,
                diagnostic=None,
                group_repeatability_report=group_repeatability,
                group_repeat_count=len(self._captures),
                group_playback_level_dbfs=levels[0],
                routing_fingerprint=self.routing_fingerprint,
                level_calibrations=tuple(item.level_calibration for item in self._captures),
                status=("group_repeatability_inconclusive" if group_repeatability is None else "group_repeatability_rejected"),
            )
        else:
            measured_routes = {
                route.emitter_index: route
                for route in self._captures[0].level_calibration.emitter_routes
            }
            route_mismatches = tuple(
                index for index in self.emitter_indices
                if measured_routes.get(index) != self._individual[index].excitation_route
            )
            if route_mismatches:
                result = GroupMeasurementResult(
                    group_name=self.group_name,
                    diagnostic=None,
                    group_repeatability_report=group_repeatability,
                    group_repeat_count=len(self._captures),
                    group_playback_level_dbfs=levels[0],
                    routing_fingerprint=self.routing_fingerprint,
                    status="emitter_excitation_route_mismatch",
                    level_calibrations=tuple(item.level_calibration for item in self._captures),
                    route_mismatched_emitters=route_mismatches,
                )
            else:
                group_mean = np.asarray(group_repeatability.mean_transfer, dtype=np.complex128)
                group_common = np.asarray(group_repeatability.valid_bins, dtype=bool)
                diagnostic = diagnose_complex_summation(
                    frequency, individual, individual_masks, group_mean, group_common,
                    emitter_indices=self.emitter_indices,
                    individual_context=self._individual_context,
                    group_context=self._group_context,
                )
                result = GroupMeasurementResult(
                    group_name=self.group_name,
                    diagnostic=diagnostic,
                    group_repeatability_report=group_repeatability,
                    group_repeat_count=len(self._captures),
                    group_playback_level_dbfs=levels[0],
                    routing_fingerprint=self.routing_fingerprint,
                    level_calibrations=tuple(item.level_calibration for item in self._captures),
                )
        if self._session_logger is not None:
            diagnostic = result.diagnostic
            self._session_logger.event(
                "group_measurement_assessed",
                group_name=self.group_name,
                status=result.status,
                diagnostic_status=None if diagnostic is None else diagnostic.status,
                emitter_indices=None if diagnostic is None else diagnostic.emitter_indices,
                frequency_bin_count=None if diagnostic is None else diagnostic.frequency_bin_count,
                common_frequency_bin_count=None if diagnostic is None else diagnostic.common_frequency_bin_count,
                frequency_min_hz=None if diagnostic is None else diagnostic.frequency_min_hz,
                frequency_max_hz=None if diagnostic is None else diagnostic.frequency_max_hz,
                weighted_rms_complex_residual_fraction=None if diagnostic is None else diagnostic.weighted_rms_complex_residual_fraction,
                weighted_median_magnitude_error_db=None if diagnostic is None else diagnostic.weighted_median_magnitude_error_db,
                weighted_median_phase_error_deg=None if diagnostic is None else diagnostic.weighted_median_phase_error_deg,
                weighted_median_predicted_cancellation_ratio=None if diagnostic is None else diagnostic.weighted_median_predicted_cancellation_ratio,
                weighted_median_measured_cancellation_ratio=None if diagnostic is None else diagnostic.weighted_median_measured_cancellation_ratio,
                weighted_median_overlap_balance=None if diagnostic is None else diagnostic.weighted_median_overlap_balance,
                unweighted_rms_complex_residual_fraction=None if diagnostic is None else diagnostic.unweighted_rms_complex_residual_fraction,
            )
        return result


@dataclass(frozen=True)
class SystemSummationReport:
    """One report covering seven individual emitters and every A10D summation group."""

    system_context_fingerprint: str
    summation_context_fingerprint: str
    individual_evidence: tuple[IndividualEmitterEvidence, ...]
    group_results: tuple[GroupMeasurementResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.system_context_fingerprint, str) or not self.system_context_fingerprint.strip():
            raise ValueError("system report requires a non-empty system context fingerprint")
        if not isinstance(self.summation_context_fingerprint, str) or not self.summation_context_fingerprint.strip():
            raise ValueError("system report requires a non-empty summation context fingerprint")
        if (not isinstance(self.individual_evidence, tuple)
                or len(self.individual_evidence) != 7
                or any(not isinstance(item, IndividualEmitterEvidence) for item in self.individual_evidence)
                or tuple(item.emitter_index for item in self.individual_evidence) != tuple(range(7))):
            raise ValueError("system report must contain all seven individual emitters in physical channel order")
        expected = tuple(name for name, _ in A10D_SUMMATION_GROUPS)
        if (not isinstance(self.group_results, tuple)
                or any(not isinstance(item, GroupMeasurementResult) for item in self.group_results)
                or tuple(item.group_name for item in self.group_results) != expected):
            raise ValueError("system report must contain every A10D summation group exactly once in canonical order")

    @property
    def complete(self) -> bool:
        """All five group measurements were acquired and assessed; diagnostics may still be inconclusive."""
        return len(self.group_results) == len(A10D_SUMMATION_GROUPS)

    @property
    def individual_emitter_count(self) -> int:
        return len(self.individual_evidence)

    @property
    def diagnostics_available(self) -> int:
        return sum(item.diagnostic is not None for item in self.group_results)

    @property
    def inconclusive_or_rejected_groups(self) -> tuple[str, ...]:
        return tuple(item.group_name for item in self.group_results if item.diagnostic is None)


def _same_individual_evidence(
    first: IndividualEmitterEvidence,
    second: IndividualEmitterEvidence,
) -> bool:
    if (
        first.emitter_index != second.emitter_index
        or first.context_fingerprint != second.context_fingerprint
        or first.system_context_fingerprint != second.system_context_fingerprint
        or first.summation_context_fingerprint != second.summation_context_fingerprint
        or first.reference_path_fingerprint != second.reference_path_fingerprint
        or first.playback_level_dbfs != second.playback_level_dbfs
        or first.microphone_calibration_fingerprint != second.microphone_calibration_fingerprint
        or first.microphone_calibration_orientation_deg != second.microphone_calibration_orientation_deg
        or first.microphone_calibration_source_sha256 != second.microphone_calibration_source_sha256
        or len(first.responses) != len(second.responses)
    ):
        return False
    for left, right in zip(first.responses, second.responses):
        if (
            not np.array_equal(left.frequencies_hz, right.frequencies_hz)
            or not np.array_equal(left.transfer, right.transfer, equal_nan=True)
            or not np.array_equal(left.valid_bins, right.valid_bins)
            or left.time_origin_samples != right.time_origin_samples
        ):
            return False
    return (
        np.array_equal(first.repeatability_report.mean_transfer, second.repeatability_report.mean_transfer, equal_nan=True)
        and np.array_equal(first.repeatability_report.valid_bins, second.repeatability_report.valid_bins)
        and np.array_equal(first.repeatability_report.frequencies_hz, second.repeatability_report.frequencies_hz)
    )


def build_system_summation_report(
    group_sessions: Mapping[str, GroupMeasurementSession],
) -> SystemSummationReport:
    """Assess all five required group sessions using one consistent set of seven individual FRFs.

    This is a completeness/aggregation operation, not a pass/fail judgement on
    the acoustic result. Individual group diagnostics retain their own status.
    """
    if not isinstance(group_sessions, Mapping):
        raise TypeError("group_sessions must be a mapping keyed by canonical A10D group name")
    expected_names = tuple(name for name, _ in A10D_SUMMATION_GROUPS)
    if set(group_sessions) != set(expected_names):
        raise ValueError("system report requires all five A10D summation groups and no extras")
    ordered_sessions = []
    for name in expected_names:
        session = group_sessions[name]
        if not isinstance(session, GroupMeasurementSession) or session.group_name != name:
            raise TypeError("group session mapping keys must match each session's canonical group name")
        if session.remaining_repeats != 0:
            raise RuntimeError(f"group session {name} has incomplete repeated captures")
        ordered_sessions.append(session)

    reference = ordered_sessions[0]
    system_fingerprint = reference.system_context_fingerprint
    summation_fingerprint = reference.summation_context.fingerprint()
    canonical_individual: dict[int, IndividualEmitterEvidence] = {}
    for session in ordered_sessions:
        require_compatible_summation_contexts(reference.summation_context, session.summation_context)
        if session.system_context_fingerprint != system_fingerprint:
            raise ValueError("group sessions belong to different system contexts")
        if session.summation_context.fingerprint() != summation_fingerprint:
            raise ValueError("group sessions use different summation contexts")
        for index, evidence in session.individual_evidence.items():
            previous = canonical_individual.get(index)
            if previous is not None and not _same_individual_evidence(previous, evidence):
                raise ValueError(f"group sessions use inconsistent individual evidence for emitter {index}")
            canonical_individual[index] = evidence

    if set(canonical_individual) != set(range(7)):
        raise ValueError("the complete system report requires verified evidence for all seven physical emitters")
    results = tuple(session.assess() for session in ordered_sessions)
    return SystemSummationReport(
        system_context_fingerprint=system_fingerprint,
        summation_context_fingerprint=summation_fingerprint,
        individual_evidence=tuple(canonical_individual[index] for index in range(7)),
        group_results=results,
    )
