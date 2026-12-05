"""Explicit measurement workflow; DSP changes always require human action."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum


class MeasurementState(str, Enum):
    PREPARE_ROUTING = "prepare_routing"
    WAIT_ROUTING_CONFIRMATION = "wait_routing_confirmation"
    PLAYBACK_CAPTURE = "playback_capture"
    QUALITY_CHECK = "quality_check"
    ANALYSIS = "analysis"
    REPEAT_MEASUREMENT = "repeat_measurement"
    REPEATABILITY_CHECK = "repeatability_check"
    RECOMMENDATION = "recommendation"
    WAIT_MANUAL_DSP_EDIT = "wait_manual_dsp_edit"
    VERIFY_MEASUREMENT = "verify_measurement"
    COMPLETE = "complete"
    RETRY = "retry"
    REJECTED = "rejected"


@dataclass
class MeasurementWorkflow:
    speaker_id: str
    state: MeasurementState = MeasurementState.PREPARE_ROUTING
    routing_confirmed: bool = False
    recommendation_confirmed: bool = False
    verification_passed: bool = False
    required_repeats: int = 3
    completed_repeats: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.required_repeats, int) or self.required_repeats < 2:
            raise ValueError("required_repeats must be an integer of at least 2")

    def routing_prepared(self) -> None:
        if self.state is not MeasurementState.PREPARE_ROUTING:
            raise RuntimeError("routing preparation is not expected in this state")
        self.state = MeasurementState.WAIT_ROUTING_CONFIRMATION

    def confirm_routing(self) -> None:
        if self.state is not MeasurementState.WAIT_ROUTING_CONFIRMATION:
            raise RuntimeError("routing confirmation is not currently expected")
        self.routing_confirmed = True
        self.state = MeasurementState.PLAYBACK_CAPTURE

    def capture_finished(self) -> None:
        if self.state is not MeasurementState.PLAYBACK_CAPTURE:
            raise RuntimeError("capture is not active")
        self.state = MeasurementState.QUALITY_CHECK

    def quality_result(self, accepted: bool) -> None:
        if self.state is not MeasurementState.QUALITY_CHECK:
            raise RuntimeError("quality check is not expected in this state")
        self.state = MeasurementState.ANALYSIS if accepted else MeasurementState.RETRY

    def restart_after_retry(self) -> None:
        if self.state is not MeasurementState.RETRY:
            raise RuntimeError("workflow can restart only after a retry result")
        self.routing_confirmed = False
        self.recommendation_confirmed = False
        self.verification_passed = False
        self.completed_repeats = 0
        self.state = MeasurementState.PREPARE_ROUTING

    def analysis_finished(self, has_valid_measurement: bool) -> None:
        if self.state is not MeasurementState.ANALYSIS:
            raise RuntimeError("analysis is not active")
        if not has_valid_measurement:
            self.state = MeasurementState.REJECTED
            return
        self.completed_repeats += 1
        self.state = (
            MeasurementState.REPEAT_MEASUREMENT
            if self.completed_repeats < self.required_repeats
            else MeasurementState.REPEATABILITY_CHECK
        )

    def start_repeat_measurement(self) -> None:
        if self.state is not MeasurementState.REPEAT_MEASUREMENT:
            raise RuntimeError("a repeat measurement is not currently expected")
        if not self.routing_confirmed:
            raise RuntimeError("DSP routing must remain confirmed for repeat measurement")
        # The same DSP routing and microphone position are retained. No DSP
        # settings are changed between repeats.
        self.state = MeasurementState.PLAYBACK_CAPTURE

    def repeatability_result(self, accepted: bool) -> None:
        if self.state is not MeasurementState.REPEATABILITY_CHECK:
            raise RuntimeError("repeatability check is not expected")
        self.state = MeasurementState.RECOMMENDATION if accepted else MeasurementState.RETRY

    def recommendation_presented(self) -> None:
        if self.state is not MeasurementState.RECOMMENDATION:
            raise RuntimeError("no recommendation is awaiting presentation")
        self.state = MeasurementState.WAIT_MANUAL_DSP_EDIT

    def confirm_manual_dsp_edit(self) -> None:
        if self.state is not MeasurementState.WAIT_MANUAL_DSP_EDIT:
            raise RuntimeError("manual DSP edit is not expected")
        self.recommendation_confirmed = True
        self.state = MeasurementState.VERIFY_MEASUREMENT

    def verification_result(self, passed: bool) -> None:
        if self.state is not MeasurementState.VERIFY_MEASUREMENT:
            raise RuntimeError("verification measurement is not expected")
        self.verification_passed = passed
        self.state = MeasurementState.COMPLETE if passed else MeasurementState.RETRY
