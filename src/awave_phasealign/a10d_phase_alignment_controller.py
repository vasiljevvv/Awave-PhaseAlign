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

_PHYSICAL_DELAY_STAGE_ID = "apply-physical-arrival-delays"
_POST_DELAY_STAGE_ID = "verify-post-physical-delay-measurements"
_PHASE_STAGE_ID = "apply-phase-alignment"
_POST_DELAY_FINGERPRINT_KEY = "alignment.post_physical_delay_dsp_fingerprint"


class A10DPhaseAlignmentController:
    """Enforce the physical-delay, fresh-measurement, then phase sequence.

    A controller can be reconstructed from a saved GuidedWorkflow while it is
    paused at one of the deferred A10D stages. The confirmed journal and stage
    definitions are the source of truth; transient Python flags are rebuilt
    from that persisted workflow state.
    """

    def __init__(self, workflow: GuidedWorkflow, current_state: A10DDSPState):
        if not isinstance(workflow, GuidedWorkflow):
            raise TypeError("workflow must be a GuidedWorkflow")
        if not isinstance(current_state, A10DDSPState):
            raise TypeError("current_state must be an A10DDSPState")
        current_state.require_confirmed_complete()

        stage_ids = tuple(stage.stage_id for stage in workflow.stages)
        journal_ids = tuple(entry.stage_id for entry in workflow.journal)
        if (
            _PHYSICAL_DELAY_STAGE_ID in stage_ids
            and stage_ids.index(_PHYSICAL_DELAY_STAGE_ID) == 0
        ):
            raise RuntimeError(
                "initial guided measurement stages must precede the physical-delay stage"
            )
        if (
            _POST_DELAY_STAGE_ID in journal_ids
            and _PHYSICAL_DELAY_STAGE_ID not in journal_ids
        ):
            raise RuntimeError(
                "post-delay confirmation has no confirmed physical-delay history"
            )
        if (
            _PHASE_STAGE_ID in journal_ids
            and _POST_DELAY_STAGE_ID not in journal_ids
        ):
            raise RuntimeError(
                "phase confirmation has no confirmed post-delay measurement history"
            )
        current_stage_id = (
            None if workflow.is_complete else workflow.current_stage.stage_id
        )
        resumable_stage_ids = {
            _PHYSICAL_DELAY_STAGE_ID,
            _POST_DELAY_STAGE_ID,
            _PHASE_STAGE_ID,
        }
        if not workflow.is_complete and current_stage_id not in resumable_stage_ids:
            raise RuntimeError(
                "initial guided measurement workflow must be complete before "
                "the controller can resume a deferred A10D stage"
            )

        self.workflow = workflow
        self.current_state = current_state
        self._post_delay_fingerprint: str | None = None
        self._post_delay_confirmed = _POST_DELAY_STAGE_ID in journal_ids
        self._phase_stage_present = _PHASE_STAGE_ID in stage_ids
        self._recommendations = None

        # A confirmed physical-delay stage binds the workflow to the DSP state
        # currently entered by the user. It remains a hard gate until the phase
        # plan itself has been confirmed; after that, delay values may change.
        if _PHYSICAL_DELAY_STAGE_ID in journal_ids and not (
            _PHASE_STAGE_ID in journal_ids
        ):
            require_confirmed_physical_delay_baseline(workflow, current_state)

        if self._post_delay_confirmed:
            workflow.require_stage_confirmation(_POST_DELAY_STAGE_ID)
            saved_fingerprint = workflow.confirmed_snapshot.as_dict().get(
                _POST_DELAY_FINGERPRINT_KEY
            )
            if not isinstance(saved_fingerprint, str) or not saved_fingerprint:
                raise RuntimeError(
                    "saved post-delay workflow is missing its DSP-state fingerprint"
                )
            self._post_delay_fingerprint = saved_fingerprint
            if (
                _PHASE_STAGE_ID not in journal_ids
                and saved_fingerprint != current_state.fingerprint()
            ):
                raise RuntimeError(
                    "saved post-delay measurement baseline differs from the currently confirmed DSP state"
                )

        # If the post-delay stage is pending, validate its saved target before
        # allowing the user to resume it. This prevents a changed DSP snapshot
        # from being mistaken for the state under which the fresh captures ran.
        if current_stage_id == _POST_DELAY_STAGE_ID and not self._post_delay_confirmed:
            require_confirmed_physical_delay_baseline(workflow, current_state)
            action = next(
                (
                    item for item in workflow.current_stage.actions
                    if item.key == _POST_DELAY_FINGERPRINT_KEY
                ),
                None,
            )
            if action is None or action.desired_value != current_state.fingerprint():
                raise RuntimeError(
                    "pending post-delay stage does not match the currently confirmed DSP state"
                )
            self._post_delay_fingerprint = current_state.fingerprint()

        # A pending phase stage must still be based on the exact post-delay
        # state. Once that phase stage is confirmed, the DSP may legitimately
        # contain its recommended delay changes, so only the journal is used
        # to prevent a second optimization after restoration.
        if current_stage_id == _PHASE_STAGE_ID and _PHASE_STAGE_ID not in journal_ids:
            if not self._post_delay_confirmed:
                raise RuntimeError(
                    "pending phase stage has no confirmed post-delay measurement history"
                )
            if self._post_delay_fingerprint != current_state.fingerprint():
                raise RuntimeError(
                    "pending phase stage DSP state differs from its post-delay measurement baseline"
                )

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
            entry.stage_id == _PHYSICAL_DELAY_STAGE_ID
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
            if acknowledged_action_ids:
                raise RuntimeError(
                    "current stage is already confirmed; no additional acknowledgements are accepted"
                )
        else:
            self.workflow.confirm_current_stage(acknowledged_action_ids)
        self.workflow.advance()
        if stage_id == _POST_DELAY_STAGE_ID:
            self._post_delay_confirmed = True

    def append_post_delay_measurement_stage(
        self, current_state: A10DDSPState, *, sessions: Sequence
    ):
        """Validate fresh repeatable captures and append their confirmation."""
        if not self.workflow.is_complete:
            raise RuntimeError(
                "physical-delay application stage must be confirmed before new captures"
            )
        if self._post_delay_confirmed or self._phase_stage_present:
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
        """Run phase-only optimization after confirmed post-delay evidence."""
        if alignment_scope != "front_stage":
            raise ValueError(
                "A10D phase controller supports only front_stage; rigid "
                "subwoofer integration and rear fill require separate workflow stages"
            )
        if self._phase_stage_present:
            raise RuntimeError(
                "phase-alignment stage already exists in the saved workflow; "
                "resume or confirm that stage instead of optimizing again"
            )
        if not self._post_delay_confirmed:
            raise RuntimeError(
                "phase optimization is locked until all seven post-delay sessions "
                "have been validated and their workflow stage explicitly confirmed"
            )
        if not self.workflow.is_complete:
            raise RuntimeError(
                "post-delay measurement confirmation must be advanced before optimization"
            )
        require_confirmed_physical_delay_baseline(self.workflow, self.current_state)
        if self._post_delay_fingerprint != self.current_state.fingerprint():
            raise RuntimeError(
                "confirmed DSP state changed after post-delay measurements"
            )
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
            raise RuntimeError(
                "optimizer result is not bound to the confirmed post-delay DSP state"
            )
        stage = build_dsp_adjustment_stage(
            result, self.current_state, workflow=self.workflow,
        )
        if stage.stage_id != _PHASE_STAGE_ID:
            stage = type(stage)(_PHASE_STAGE_ID, stage.title, stage.actions)
        self.workflow.append_stages((stage,))
        self._phase_stage_present = True
        self._recommendations = result
        return result, stage
