"""Guided, user-confirmed setup workflow independent of any UI or audio backend.

The module models instructions and acknowledgements only. Acknowledgement is
not hardware read-back: the application cannot infer that the physical DSP
state actually matches the values entered here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TypeAlias


ConfigValue: TypeAlias = str | int | float | bool | None
SCHEMA_VERSION = 1


def _validate_config_value(value: ConfigValue) -> None:
    if value is not None and not isinstance(value, (str, int, float, bool)):
        raise TypeError("configuration values must be JSON scalar values")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("configuration float values must be finite")


@dataclass(frozen=True)
class DSPConfigurationSnapshot:
    """Last user-confirmed DSP/routing state, represented as stable key/value pairs."""

    values: tuple[tuple[str, ConfigValue], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.values, tuple):
            raise TypeError("snapshot values must be a tuple")
        seen: set[str] = set()
        for item in self.values:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("snapshot entries must be (key, value) tuples")
            key, value = item
            if not isinstance(key, str) or not key.strip():
                raise ValueError("snapshot keys must be non-empty strings")
            if key in seen:
                raise ValueError(f"duplicate snapshot key: {key}")
            seen.add(key)
            _validate_config_value(value)

    def as_dict(self) -> dict[str, ConfigValue]:
        return dict(self.values)

    def with_updates(self, updates: dict[str, ConfigValue]) -> "DSPConfigurationSnapshot":
        merged = self.as_dict()
        for key, value in updates.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("configuration keys must be non-empty strings")
            _validate_config_value(value)
            merged[key] = value
        return DSPConfigurationSnapshot(tuple(sorted(merged.items())))


@dataclass(frozen=True)
class WorkflowAction:
    """One explicit physical operation required before a workflow stage can proceed."""

    action_id: str
    key: str
    category: str
    instruction: str
    desired_value: ConfigValue

    def __post_init__(self) -> None:
        for name in ("action_id", "key", "category", "instruction"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        _validate_config_value(self.desired_value)


@dataclass(frozen=True)
class WorkflowStage:
    stage_id: str
    title: str
    actions: tuple[WorkflowAction, ...]
    auto_confirm_if_unchanged: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.auto_confirm_if_unchanged, bool):
            raise TypeError("auto_confirm_if_unchanged must be boolean")
        if not isinstance(self.stage_id, str) or not self.stage_id.strip():
            raise ValueError("stage_id must be a non-empty string")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("stage title must be a non-empty string")
        if not isinstance(self.actions, tuple):
            raise TypeError("stage actions must be a tuple")
        if any(not isinstance(action, WorkflowAction) for action in self.actions):
            raise TypeError("stage actions must contain WorkflowAction instances")
        ids = [action.action_id for action in self.actions]
        if len(ids) != len(set(ids)):
            raise ValueError("action IDs must be unique within a stage")
        keys = [action.key for action in self.actions]
        if len(keys) != len(set(keys)):
            raise ValueError("configuration keys must be unique within a stage")


@dataclass(frozen=True)
class WorkflowJournalEntry:
    stage_id: str
    acknowledged_action_ids: tuple[str, ...]
    changed_keys: tuple[str, ...]
    acknowledgement: str = "user_confirmed"


class GuidedWorkflow:
    """Sequential guided setup with differential instructions and explicit gates.

    The caller supplies stage content; presentation, DSP communication and
    measurement execution remain outside this domain object.
    """

    def __init__(
        self,
        stages: tuple[WorkflowStage, ...],
        *,
        confirmed_snapshot: DSPConfigurationSnapshot | None = None,
        session_logger=None,
    ) -> None:
        if not isinstance(stages, tuple) or not stages:
            raise ValueError("at least one workflow stage is required")
        if any(not isinstance(stage, WorkflowStage) for stage in stages):
            raise TypeError("stages must contain WorkflowStage instances")
        stage_ids = [stage.stage_id for stage in stages]
        if len(stage_ids) != len(set(stage_ids)):
            raise ValueError("stage IDs must be unique")
        all_action_ids = [
            action.action_id for stage in stages for action in stage.actions
        ]
        if len(all_action_ids) != len(set(all_action_ids)):
            raise ValueError("action IDs must be globally unique")
        if confirmed_snapshot is not None and not isinstance(
            confirmed_snapshot, DSPConfigurationSnapshot
        ):
            raise TypeError("confirmed_snapshot must be a DSPConfigurationSnapshot")
        self._stages = stages
        self._snapshot = confirmed_snapshot or DSPConfigurationSnapshot()
        self._stage_index = 0
        self._journal: list[WorkflowJournalEntry] = []
        if session_logger is not None and not callable(getattr(session_logger, 'event', None)):
            raise TypeError('session_logger must provide an event() method')
        self._session_logger = session_logger
        self._change_listeners = []
        if self._session_logger is not None:
            self._session_logger.event(
                'guided_workflow_created', stage_ids=stage_ids, stage_count=len(stages),
                stages=[{
                    "stage_id": stage.stage_id,
                    "title": stage.title,
                    "actions": [{
                        "action_id": action.action_id,
                        "key": action.key,
                        "category": action.category,
                        "instruction": action.instruction,
                        "desired_value": action.desired_value,
                    } for action in stage.actions],
                } for stage in stages],
            )

    def set_session_logger(self, session_logger) -> None:
        """Attach or detach the structured logger used for subsequent workflow events."""
        if session_logger is not None and not callable(getattr(session_logger, "event", None)):
            raise TypeError("session_logger must provide an event() method")
        if session_logger is self._session_logger:
            return
        self._session_logger = session_logger
        if session_logger is not None:
            session_logger.event(
                "guided_workflow_logger_attached",
                current_stage=self.current_stage.stage_id,
                journal_entries=len(self._journal),
            )

    def add_change_listener(self, listener) -> None:
        """Register a lightweight callback for durable workflow state changes."""
        if not callable(listener):
            raise TypeError("listener must be callable")
        if listener not in self._change_listeners:
            self._change_listeners.append(listener)

    def remove_change_listener(self, listener) -> None:
        """Remove a previously registered workflow change callback."""
        if listener in self._change_listeners:
            self._change_listeners.remove(listener)

    def _notify_change(self, event: str) -> None:
        for listener in tuple(self._change_listeners):
            listener(self, event)

    @property
    def stages(self) -> tuple[WorkflowStage, ...]:
        """Immutable definitions for restoring controllers around saved stages."""
        return self._stages

    @property
    def current_stage(self) -> WorkflowStage:
        return self._stages[self._stage_index]

    @property
    def confirmed_snapshot(self) -> DSPConfigurationSnapshot:
        return self._snapshot

    @property
    def journal(self) -> tuple[WorkflowJournalEntry, ...]:
        return tuple(self._journal)

    @property
    def is_complete(self) -> bool:
        return self._stage_index == len(self._stages)

    @property
    def pending_actions(self) -> tuple[WorkflowAction, ...]:
        if self.is_complete:
            return ()
        known = self._snapshot.as_dict()
        return tuple(
            action for action in self.current_stage.actions
            if known.get(action.key, object()) != action.desired_value
        )

    @property
    def current_stage_confirmed(self) -> bool:
        if self.is_complete:
            return True
        if self._journal and self._journal[-1].stage_id == self.current_stage.stage_id:
            return True
        # A stage may be skipped only when every required value is already
        # present in the last user-confirmed snapshot. Empty stages and stages
        # that require capture/listening/manual work never auto-complete.
        return bool(
            self.current_stage.auto_confirm_if_unchanged
            and self.current_stage.actions
            and not self.pending_actions
        )

    def confirm_current_stage(self, acknowledged_action_ids: tuple[str, ...]) -> None:
        """Record explicit user acknowledgement of every currently required change."""
        if self.is_complete:
            raise RuntimeError("workflow is already complete")
        if self.current_stage_confirmed:
            raise RuntimeError("current stage has already been confirmed")
        if not isinstance(acknowledged_action_ids, tuple):
            raise TypeError("acknowledged_action_ids must be a tuple")
        if any(not isinstance(item, str) for item in acknowledged_action_ids):
            raise TypeError("acknowledged action IDs must be strings")
        if len(acknowledged_action_ids) != len(set(acknowledged_action_ids)):
            raise ValueError("acknowledged action IDs must be unique")
        required = {action.action_id for action in self.pending_actions}
        supplied = set(acknowledged_action_ids)
        if supplied != required:
            missing = sorted(required - supplied)
            unexpected = sorted(supplied - required)
            raise RuntimeError(
                f"stage confirmation mismatch; missing={missing}, unexpected={unexpected}"
            )
        updates = {action.key: action.desired_value for action in self.current_stage.actions}
        changed_keys = tuple(sorted(
            key for key, value in updates.items()
            if self._snapshot.as_dict().get(key, object()) != value
        ))
        self._snapshot = self._snapshot.with_updates(updates)
        self._journal.append(WorkflowJournalEntry(
            stage_id=self.current_stage.stage_id,
            acknowledged_action_ids=tuple(sorted(supplied)),
            changed_keys=changed_keys,
        ))
        if self._session_logger is not None:
            confirmed_values = self._snapshot.as_dict()
            self._session_logger.event(
                'workflow_stage_confirmed', stage_id=self.current_stage.stage_id,
                acknowledged_action_ids=tuple(sorted(supplied)), changed_keys=changed_keys,
                confirmed_values={key: confirmed_values[key] for key in updates},
            )
        self._notify_change("stage_confirmed")

    def advance(self) -> None:
        if self.is_complete:
            raise RuntimeError("workflow is already complete")
        if not self.current_stage_confirmed:
            raise RuntimeError("current stage must be explicitly confirmed before advancing")
        previous = self.current_stage.stage_id
        if not (self._journal and self._journal[-1].stage_id == previous):
            # Persist an auditable system acknowledgement without claiming the
            # user performed an operation that was unnecessary.
            self._journal.append(WorkflowJournalEntry(
                stage_id=previous,
                acknowledged_action_ids=(),
                changed_keys=(),
                acknowledgement="already_confirmed",
            ))
            if self._session_logger is not None:
                self._session_logger.event(
                    "workflow_stage_already_confirmed", stage_id=previous,
                    reason="confirmed_snapshot_matches_all_stage_values",
                )
        self._stage_index += 1
        if self._session_logger is not None:
            self._session_logger.event('workflow_stage_advanced', previous_stage_id=previous,
                                       next_stage_id=None if self.is_complete else self.current_stage.stage_id,
                                       is_complete=self.is_complete)
        self._notify_change("stage_advanced")

    def append_stages(self, stages: tuple[WorkflowStage, ...]) -> None:
        """Append newly generated stages after the current workflow is complete.

        This supports genuinely deferred work such as rear-fill instructions:
        they are created only after accepted front measurements and optimizer
        results exist. Existing stage history and confirmed snapshot remain
        intact. Appending during an unfinished stage is rejected.
        """
        if not self.is_complete:
            raise RuntimeError("new workflow stages can only be appended after completion")
        if not isinstance(stages, tuple) or not stages:
            raise ValueError("appended stages must be a non-empty tuple")
        if any(not isinstance(stage, WorkflowStage) for stage in stages):
            raise TypeError("appended stages must contain WorkflowStage instances")
        existing_stage_ids = {stage.stage_id for stage in self._stages}
        new_stage_ids = [stage.stage_id for stage in stages]
        if len(new_stage_ids) != len(set(new_stage_ids)) or existing_stage_ids.intersection(new_stage_ids):
            raise ValueError("appended workflow stage IDs must be globally unique")
        existing_action_ids = {
            action.action_id for stage in self._stages for action in stage.actions
        }
        new_action_ids = [
            action.action_id for stage in stages for action in stage.actions
        ]
        if (len(new_action_ids) != len(set(new_action_ids))
                or existing_action_ids.intersection(new_action_ids)):
            raise ValueError("appended workflow action IDs must be globally unique")
        self._stages = self._stages + stages
        if self._session_logger is not None:
            self._session_logger.event(
                "guided_workflow_stages_appended",
                stage_ids=new_stage_ids,
                stage_count=len(stages),
                stage_index=self._stage_index,
                stages=[
                    {
                        "stage_id": stage.stage_id,
                        "title": stage.title,
                        "actions": [
                            {
                                "action_id": action.action_id,
                                "key": action.key,
                                "category": action.category,
                                "instruction": action.instruction,
                                "desired_value": action.desired_value,
                            }
                            for action in stage.actions
                        ],
                    }
                    for stage in stages
                ],
            )
        self._notify_change("stages_appended")

    def require_stage_confirmation(self, stage_id: str) -> None:
        """Gate an operation on a previously user-confirmed stage."""
        if not isinstance(stage_id, str) or not stage_id.strip():
            raise ValueError("stage_id must be a non-empty string")
        entry = next((item for item in self._journal if item.stage_id == stage_id), None)
        if entry is None:
            raise RuntimeError(f"required stage has not been user-confirmed: {stage_id}")
        stage = next(stage for stage in self._stages if stage.stage_id == stage_id)
        if entry.acknowledgement == "already_confirmed" and (
            not stage.auto_confirm_if_unchanged
            or entry.acknowledged_action_ids
            or entry.changed_keys
        ):
            raise RuntimeError(f"invalid automatic confirmation for stage: {stage_id}")
        current_values = self._snapshot.as_dict()
        if any(
            current_values.get(action.key, object()) != action.desired_value
            for action in stage.actions
        ):
            raise RuntimeError(
                f"confirmed stage configuration has since changed: {stage_id}"
            )

    def require_stage_acknowledgement(self, stage_id: str) -> WorkflowJournalEntry:
        """Require historical acknowledgement without requiring its values to remain current.

        Use this only for evidence that a prerequisite was completed. Call
        require_stage_confirmation() when the stage's configuration must still
        match the current snapshot (for example, an active routing setup).
        """
        if not isinstance(stage_id, str) or not stage_id.strip():
            raise ValueError("stage_id must be a non-empty string")
        stage = next((item for item in self._stages if item.stage_id == stage_id), None)
        if stage is None:
            raise ValueError(f"unknown workflow stage: {stage_id}")
        entry = next((item for item in self._journal if item.stage_id == stage_id), None)
        if entry is None:
            raise RuntimeError(f"required stage has not been acknowledged: {stage_id}")
        if entry.acknowledgement == "already_confirmed":
            if (not stage.auto_confirm_if_unchanged
                    or entry.acknowledged_action_ids or entry.changed_keys):
                raise RuntimeError(f"invalid automatic acknowledgement for stage: {stage_id}")
        elif entry.acknowledgement == "user_confirmed":
            action_ids = {action.action_id for action in stage.actions}
            stage_keys = {action.key for action in stage.actions}
            if (not set(entry.acknowledged_action_ids).issubset(action_ids)
                    or not set(entry.changed_keys).issubset(stage_keys)):
                raise RuntimeError(f"invalid acknowledgement record for stage: {stage_id}")
        else:
            raise RuntimeError(f"unsupported acknowledgement type for stage: {stage_id}")
        return entry

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "stage_ids": [stage.stage_id for stage in self._stages],
            "stage_index": self._stage_index,
            "confirmed_snapshot": [
                [key, value] for key, value in self._snapshot.values
            ],
            "journal": [
                {
                    "stage_id": entry.stage_id,
                    "acknowledged_action_ids": list(entry.acknowledged_action_ids),
                    "changed_keys": list(entry.changed_keys),
                    "acknowledgement": entry.acknowledgement,
                }
                for entry in self._journal
            ],
        }

    @classmethod
    def from_dict(cls, stages: tuple[WorkflowStage, ...], payload: dict, *, session_logger=None) -> "GuidedWorkflow":
        if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported guided workflow schema")
        expected_ids = [stage.stage_id for stage in stages]
        if payload.get("stage_ids") != expected_ids:
            raise ValueError("workflow stage definitions do not match saved project state")
        snapshot_data = payload.get("confirmed_snapshot")
        if not isinstance(snapshot_data, list):
            raise ValueError("saved confirmed_snapshot must be a list")
        if any(not isinstance(item, list) or len(item) != 2 for item in snapshot_data):
            raise ValueError("saved snapshot entries must be two-item lists")
        snapshot = DSPConfigurationSnapshot(tuple((item[0], item[1]) for item in snapshot_data))
        workflow = cls(stages, confirmed_snapshot=snapshot, session_logger=session_logger)
        index = payload.get("stage_index")
        if type(index) is not int or not 0 <= index <= len(stages):
            raise ValueError("saved stage_index is invalid")
        journal_data = payload.get("journal")
        if not isinstance(journal_data, list):
            raise ValueError("saved journal must be a list")
        stage_by_id = {stage.stage_id: stage for stage in stages}
        journal: list[WorkflowJournalEntry] = []
        for raw in journal_data:
            if not isinstance(raw, dict):
                raise ValueError("saved journal entry must be an object")
            stage_id = raw.get("stage_id")
            acknowledged = raw.get("acknowledged_action_ids")
            changed = raw.get("changed_keys")
            if stage_id not in stage_by_id or not isinstance(acknowledged, list) or not isinstance(changed, list):
                raise ValueError("saved journal entry is invalid")
            if (any(not isinstance(item, str) for item in acknowledged + changed)
                    or len(acknowledged) != len(set(acknowledged))
                    or len(changed) != len(set(changed))):
                raise ValueError("saved journal action IDs and keys must be unique strings")
            stage = stage_by_id[stage_id]
            valid_ids = {action.action_id for action in stage.actions}
            valid_keys = {action.key for action in stage.actions}
            expected_acknowledged = {
                action.action_id for action in stage.actions if action.key in set(changed)
            }
            acknowledgement = raw.get("acknowledgement")
            automatic_entry_valid = (
                acknowledgement == "already_confirmed"
                and stage.auto_confirm_if_unchanged
                and not acknowledged
                and not changed
            )
            user_entry_valid = acknowledgement == "user_confirmed"
            if (any(item not in valid_ids for item in acknowledged)
                    or any(item not in valid_keys for item in changed)
                    or set(acknowledged) != expected_acknowledged
                    or not (user_entry_valid or automatic_entry_valid)):
                raise ValueError("saved journal entry does not match workflow definition")
            journal.append(WorkflowJournalEntry(
                stage_id, tuple(acknowledged), tuple(changed), acknowledgement
            ))
        # The journal may include the current stage when the user has
        # acknowledged it but has not yet advanced. This state must survive
        # closing/reopening the project without repeating the acknowledgement.
        valid_journal_lengths = {index}
        if index < len(stages):
            valid_journal_lengths.add(index + 1)
        if len(journal) not in valid_journal_lengths:
            raise ValueError("saved journal length does not match stage index")
        if [entry.stage_id for entry in journal] != expected_ids[:len(journal)]:
            raise ValueError("saved journal is not a valid sequential history")
        # Earlier stages are historical: a later, valid stage may deliberately
        # overwrite shared routing keys (for example LEFT -> RIGHT input).
        # Only the most recently confirmed stage must agree with the current
        # snapshot. Older acknowledgements remain in the journal but are no
        # longer valid gates once their configuration has been superseded.
        snapshot_values = snapshot.as_dict()
        if journal:
            latest_stage = stage_by_id[journal[-1].stage_id]
            for action in latest_stage.actions:
                if snapshot_values.get(action.key, object()) != action.desired_value:
                    raise ValueError("saved snapshot conflicts with latest confirmed workflow state")
        workflow._stage_index = index
        workflow._journal = journal
        if workflow._session_logger is not None:
            workflow._session_logger.event('guided_workflow_restored', stage_index=index,
                                           journal_entries=len(journal),
                                           is_complete=workflow.is_complete)
        return workflow
