"""Orchestrate the confirmed A10D physical-delay to phase-alignment sequence.

This controller coordinates domain services only. It does not capture audio,
write to the DSP, or treat user acknowledgement as hardware read-back.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .a10d_dsp_state import A10DDSPState
from .a10d_guided_plan import (
    append_physical_delay_adjustment_stage,
    build_dsp_adjustment_stage,
    build_post_physical_delay_measurement_stage,
    require_confirmed_physical_delay_baseline,
)
from .guided_workflow import GuidedWorkflow
from .system_session_optimizer import optimize_measured_system

_POST_DELAY_STAGE_ID = "verify-post-physical-delay-measurements"
_PHASE_STAGE_ID = "apply-phase-alignment"


class A10DPhaseAlignmentController:
    """Enforce the physical-delay, fresh-measurement, then phase sequence.

    All seven emitter sessions are required at both measurement gates. The
    phase optimizer is inaccessible until the user has confirmed the post-delay
    measurement stage. Its result is bound to the exact confirmed DSP state.
    """

    def __init__(self, workflow: GuidedWorkflow, current_state: A10DDSPState):
        if not isinstance(workflow, GuidedWorkflow):
            raise TypeError("workflow must be a GuidedWorkflow")
        if not isinstance(current_state, A10DDSPState):
            raise TypeError("current_state must be an A10DDSPState")
        if not workflow.is_complete:
            raise RuntimeError("initial guided measurement workflow must be complete")
        current_state.require_confirmed_complete()
        self.workflow = workflow
        self.current_state = current_state
        self._post_delay_fingerprint: str | None = None
        self._post_delay_confirmed = False
        self._recommendations = None

    @property
    def phase_optimization_unlocked(self) -> bool:
        return self._post_delay_confirmed

    @property
    def recommendations(self):
        return self._recommendations

    def append_physical_delay_stage(
        self, sessions, current_delay_ms, *, max_relative_uncertainty_ms: float
    ):
        """Derive and append the first all-emitter physical delay proposal."""
        if not self.workflow.is_complete:
            raise RuntimeError("initial guided measurement workflow must be complete")
        if self.workflow.journal and any(
            entry.stage_id == "apply-physical-arrival-delays"
            for entry in self.workflow.journal
        ):
            raise RuntimeError("physical-delay stage has already been confirmed")
        return append_physical_delay_adjustment_stage(
            self.workflow, sessions, self.current_state, current_delay_ms,
            max_relative_uncertainty_ms=max_relative_uncertainty_ms,
        )

    def confirm_current_stage(self, acknowledged_action_ids: tuple[str, ...]) -> None:
        """Record explicit user acknowledgement and advance exactly one stage."""
        if self.workflow.is_complete:
            raise RuntimeError("there is no pending workflow stage to confirm")
        if not isinstance(acknowledged_action_ids, tuple):
            raise TypeError("acknowledged_action_ids must be a tuple")
        stage_id = self.workflow.current_stage.stage_id
        if self.workflow.current_stage_confirmed:
            # Unchanged stages and restored, already-confirmed stages must be
            # advanced without asking the user to confirm the same state again.
            if acknowledged_action_ids:
                raise RuntimeError("current stage is already confirmed; no additional acknowledgements are accepted")
        else:
            self.workflow.confirm_current_stage(acknowledged_action_ids)
        self.workflow.advance()
        if stage_id == _POST_DELAY_STAGE_ID:
            self._post_delay_confirmed = True

    def append_post_delay_measurement_stage(
        self, current_state: A10DDSPState, *, sessions: Sequence
    ):
        """Validate fresh repeatable/linear captures and append their confirmation."""
        if not self.workflow.is_complete:
            raise RuntimeError("physical-delay application stage must be confirmed before new captures")
        if self._post_delay_confirmed:
            raise RuntimeError("post-delay measurement stage has already been confirmed")
        require_confirmed_physical_delay_baseline(self.workflow, current_state)
        stage = build_post_physical_delay_measurement_stage(
            current_state, workflow=self.workflow, sessions=sessions,
        )
        self.workflow.append_stages((stage,))
        self._post_delay_fingerprint = current_state.fingerprint()
        self.current_state = current_state
        return stage

    def optimize_phase(
        self,
        sessions: Sequence,
        *,
        delay_candidates_ms: np.ndarray,
        alignment_scope: str = "front_stage",
        allow_polarity_inversion: bool = True,
        max_iterations: int = 20,
    ):
        """Run phase-only optimization after confirmed post-delay evidence.

        The measured-system optimizer independently validates accepted sessions,
        contexts, crossover metadata and repeatability. This controller adds the
        temporal-order gate and ensures the returned DSP plan is based on the
        same confirmed post-delay fingerprint.
        """
        if alignment_scope != "front_stage":
            raise ValueError("A10D phase controller supports only front_stage; rigid subwoofer integration and rear fill require separate workflow stages")
        if not self._post_delay_confirmed:
            raise RuntimeError(
                "phase optimization is locked until all seven post-delay sessions "
                "have been validated and their workflow stage explicitly confirmed"
            )
        if not self.workflow.is_complete:
            raise RuntimeError("post-delay measurement confirmation must be advanced before optimization")
        require_confirmed_physical_delay_baseline(self.workflow, self.current_state)
        if self._post_delay_fingerprint != self.current_state.fingerprint():
            raise RuntimeError("confirmed DSP state changed after post-delay measurements")
        if self._recommendations is not None:
            raise RuntimeError("phase optimization has already been performed for this controller")
        result = optimize_measured_system(
            sessions,
            delay_candidates_ms=delay_candidates_ms,
            alignment_scope=alignment_scope,
            allow_polarity_inversion=allow_polarity_inversion,
            max_iterations=max_iterations,
            current_dsp_state=None,
        )
        source_fingerprint = getattr(result, "source_dsp_state_fingerprint", None)
        if source_fingerprint != self._post_delay_fingerprint:
            raise RuntimeError("optimizer result is not bound to the confirmed post-delay DSP state")
        stage = build_dsp_adjustment_stage(
            result, self.current_state, workflow=self.workflow,
        )
        if stage.stage_id != _PHASE_STAGE_ID:
            stage = type(stage)(_PHASE_STAGE_ID, stage.title, stage.actions)
        self.workflow.append_stages((stage,))
        self._recommendations = result
        return result, stage
