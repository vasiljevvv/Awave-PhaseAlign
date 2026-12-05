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
        self.state = MeasurementState.PREPARE_ROUTING

    def analysis_finished(self, has_valid_recommendation: bool) -> None:
        if self.state is not MeasurementState.ANALYSIS:
            raise RuntimeError("analysis is not active")
        self.state = MeasurementState.RECOMMENDATION if has_valid_recommendation else MeasurementState.REJECTED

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
