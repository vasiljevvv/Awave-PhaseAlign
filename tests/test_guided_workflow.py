import pytest

from awave_phasealign.guided_workflow import (
    DSPConfigurationSnapshot,
    GuidedWorkflow,
    WorkflowAction,
    WorkflowStage,
)


def _stages():
    return (
        WorkflowStage(
            "routing",
            "DSP routing",
            (
                WorkflowAction(
                    "route-cdt-r", "routing.output_2", "routing",
                    "Connect DSP output 2 to the right CDT input", "right",
                ),
                WorkflowAction(
                    "mute-others", "routing.unused_outputs", "routing",
                    "Mute all emitters except the right CDT reference", True,
                ),
            ),
        ),
        WorkflowStage(
            "alignment",
            "Manual DSP alignment",
            (
                WorkflowAction(
                    "set-delay", "dsp.output_2.delay_ms", "dsp",
                    "Set output 2 delay to 0 ms", 0.0,
                ),
                WorkflowAction(
                    "set-polarity", "dsp.output_2.polarity", "dsp",
                    "Set output 2 polarity to 0 degrees", 0,
                ),
            ),
        ),
    )


def test_guided_workflow_requires_confirmation_before_advance_or_capture():
    workflow = GuidedWorkflow(_stages())
    assert {item.action_id for item in workflow.pending_actions} == {
        "route-cdt-r", "mute-others"
    }
    with pytest.raises(RuntimeError, match="missing"):
        workflow.confirm_current_stage(("route-cdt-r",))
    with pytest.raises(RuntimeError, match="explicitly confirmed"):
        workflow.advance()
    with pytest.raises(RuntimeError, match="not been user-confirmed"):
        workflow.require_stage_confirmation("routing")

    workflow.confirm_current_stage(("route-cdt-r", "mute-others"))
    workflow.require_stage_confirmation("routing")
    workflow.advance()
    assert {item.action_id for item in workflow.pending_actions} == {
        "set-delay", "set-polarity"
    }


def test_guided_workflow_shows_only_differences_from_confirmed_snapshot():
    snapshot = DSPConfigurationSnapshot((
        ("routing.output_2", "right"),
        ("routing.unused_outputs", True),
    ))
    workflow = GuidedWorkflow(_stages(), confirmed_snapshot=snapshot)
    assert workflow.pending_actions == ()
    # Even when no changes are needed, the user must confirm the stage.
    workflow.confirm_current_stage(())
    workflow.advance()
    assert {item.action_id for item in workflow.pending_actions} == {
        "set-delay", "set-polarity"
    }


def test_guided_workflow_records_only_user_acknowledgement_not_hardware_readback():
    workflow = GuidedWorkflow(_stages())
    workflow.confirm_current_stage(("route-cdt-r", "mute-others"))
    entry = workflow.journal[0]
    assert entry.acknowledgement == "user_confirmed"
    assert entry.changed_keys == ("routing.output_2", "routing.unused_outputs")
    assert workflow.confirmed_snapshot.as_dict()["routing.output_2"] == "right"


def test_guided_workflow_persistence_round_trip_and_resume():
    stages = _stages()
    workflow = GuidedWorkflow(stages)
    workflow.confirm_current_stage(("route-cdt-r", "mute-others"))
    workflow.advance()
    restored = GuidedWorkflow.from_dict(stages, workflow.to_dict())
    assert restored.current_stage.stage_id == "alignment"
    assert restored.confirmed_snapshot == workflow.confirmed_snapshot
    assert restored.journal == workflow.journal


def test_guided_workflow_rejects_modified_stage_definitions_or_corrupt_history():
    stages = _stages()
    workflow = GuidedWorkflow(stages)
    payload = workflow.to_dict()
    payload["stage_ids"] = ["changed", "alignment"]
    with pytest.raises(ValueError, match="definitions"):
        GuidedWorkflow.from_dict(stages, payload)

    payload = workflow.to_dict()
    payload["stage_index"] = 1
    with pytest.raises(ValueError, match="journal length"):
        GuidedWorkflow.from_dict(stages, payload)


def test_guided_workflow_validates_unique_ids_and_configuration_values():
    with pytest.raises(ValueError, match="unique"):
        WorkflowStage(
            "bad", "Bad stage",
            (
                WorkflowAction("same", "a", "dsp", "Set a", 1),
                WorkflowAction("same", "b", "dsp", "Set b", 2),
            ),
        )
    with pytest.raises(ValueError, match="finite"):
        DSPConfigurationSnapshot((("delay", float("nan")),))


def test_guided_workflow_rejects_duplicate_confirmation_for_same_stage():
    workflow = GuidedWorkflow(_stages())
    workflow.confirm_current_stage(("route-cdt-r", "mute-others"))
    with pytest.raises(RuntimeError, match="already been confirmed"):
        workflow.confirm_current_stage(("route-cdt-r", "mute-others"))


def test_guided_workflow_rejects_journal_that_disagrees_with_snapshot():
    stages = _stages()
    workflow = GuidedWorkflow(stages)
    workflow.confirm_current_stage(("route-cdt-r", "mute-others"))
    payload = workflow.to_dict()
    payload["journal"][0]["acknowledged_action_ids"] = ["route-cdt-r"]
    with pytest.raises(ValueError, match="does not match"):
        GuidedWorkflow.from_dict(stages, payload)

    payload = workflow.to_dict()
    payload["confirmed_snapshot"][0][1] = "left"
    with pytest.raises(ValueError, match="conflicts"):
        GuidedWorkflow.from_dict(stages, payload)


def test_guided_workflow_restores_acknowledged_but_not_yet_advanced_stage():
    stages = _stages()
    workflow = GuidedWorkflow(stages)
    workflow.confirm_current_stage(("route-cdt-r", "mute-others"))
    restored = GuidedWorkflow.from_dict(stages, workflow.to_dict())
    assert restored.current_stage.stage_id == "routing"
    assert restored.current_stage_confirmed
    assert restored.pending_actions == ()
    with pytest.raises(RuntimeError, match="already been confirmed"):
        restored.confirm_current_stage(("route-cdt-r", "mute-others"))
    restored.advance()
    assert restored.current_stage.stage_id == "alignment"


def test_guided_workflow_rejects_routing_stage_that_was_later_overwritten():
    stages = (
        WorkflowStage(
            "route-left", "Route left input",
            (WorkflowAction("left", "routing.input", "routing", "Use left input", "left"),),
        ),
        WorkflowStage(
            "route-right", "Route right input",
            (WorkflowAction("right", "routing.input", "routing", "Use right input", "right"),),
        ),
    )
    workflow = GuidedWorkflow(stages)
    workflow.confirm_current_stage(("left",))
    workflow.advance()
    workflow.confirm_current_stage(("right",))
    with pytest.raises(RuntimeError, match="configuration has since changed"):
        workflow.require_stage_confirmation("route-left")
    workflow.require_stage_confirmation("route-right")


def test_guided_workflow_restores_history_after_later_stage_overwrites_route():
    stages = (
        WorkflowStage(
            "route-left", "Route LEFT",
            (
                WorkflowAction("input-left", "routing.input", "routing", "Use LEFT input", "left"),
                WorkflowAction("output-left", "routing.output_1", "routing", "Enable output 1", True),
            ),
        ),
        WorkflowStage(
            "route-right", "Route RIGHT",
            (
                WorkflowAction("input-right", "routing.input", "routing", "Use RIGHT input", "right"),
                WorkflowAction("output-right", "routing.output_1", "routing", "Disable output 1", False),
            ),
        ),
    )
    workflow = GuidedWorkflow(stages)
    workflow.confirm_current_stage(("input-left", "output-left"))
    workflow.advance()
    workflow.confirm_current_stage(("input-right", "output-right"))

    restored = GuidedWorkflow.from_dict(stages, workflow.to_dict())
    assert restored.current_stage.stage_id == "route-right"
    assert restored.current_stage_confirmed
    assert restored.confirmed_snapshot.as_dict() == {
        "routing.input": "right",
        "routing.output_1": False,
    }
    with pytest.raises(RuntimeError, match="configuration has since changed"):
        restored.require_stage_confirmation("route-left")
    restored.require_stage_confirmation("route-right")


def test_historical_stage_acknowledgement_survives_later_configuration_changes():
    stages = (
        WorkflowStage(
            "initial-dsp", "Initial DSP baseline",
            (WorkflowAction("initial-delay", "dsp.output_1.delay_ms", "dsp", "Record delay", 1.0),),
        ),
        WorkflowStage(
            "adjust-delay", "Measured delay adjustment",
            (WorkflowAction("adjusted-delay", "dsp.output_1.delay_ms", "dsp", "Apply measured delay", 2.5),),
        ),
    )
    workflow = GuidedWorkflow(stages)
    workflow.confirm_current_stage(("initial-delay",))
    workflow.advance()
    workflow.confirm_current_stage(("adjusted-delay",))

    # The original stage remains acknowledged, but its old value is no longer
    # the current DSP value. The strict gate must still reject it as current.
    workflow.require_stage_acknowledgement("initial-dsp")
    with pytest.raises(RuntimeError, match="configuration has since changed"):
        workflow.require_stage_confirmation("initial-dsp")
    assert workflow.confirmed_snapshot.as_dict()["dsp.output_1.delay_ms"] == 2.5


def test_guided_workflow_records_stage_confirmation_and_advance(tmp_path):
    import json
    from awave_phasealign.session_logging import SessionLogger

    logger = SessionLogger.start(tmp_path)
    stage = WorkflowStage(
        "route", "Route",
        (WorkflowAction("route-action", "routing.input", "routing", "Select LEFT", "left"),),
    )
    workflow = GuidedWorkflow((stage,), session_logger=logger)
    workflow.confirm_current_stage(("route-action",))
    workflow.advance()
    logger.close()
    records = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    names = [item["event"] for item in records]
    assert "guided_workflow_created" in names
    assert "workflow_stage_confirmed" in names
    assert "workflow_stage_advanced" in names


def test_restored_guided_workflow_continues_writing_to_same_session_log(tmp_path):
    import json
    from awave_phasealign.session_logging import SessionLogger

    stage = WorkflowStage(
        "route", "Route",
        (WorkflowAction("route-action", "routing.input", "routing", "Select LEFT", "left"),),
    )
    original = GuidedWorkflow((stage,))
    original.confirm_current_stage(("route-action",))
    payload = original.to_dict()
    logger = SessionLogger.start(tmp_path)
    restored = GuidedWorkflow.from_dict((stage,), payload, session_logger=logger)
    assert restored.current_stage_confirmed
    logger.close()
    records = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    assert any(item["event"] == "guided_workflow_restored" for item in records)


def test_guided_workflow_log_records_dsp_instructions_and_user_confirmed_values(tmp_path):
    import json
    from awave_phasealign.session_logging import SessionLogger

    stage = WorkflowStage(
        "set-delay-phase", "Set delay and phase",
        (
            WorkflowAction("delay", "dsp.output3.delay_ms", "dsp",
                           "Set output 3 delay to 4.2 ms", 4.2),
            WorkflowAction("polarity", "dsp.output3.polarity", "dsp",
                           "Set output 3 polarity to 180 degrees", 180),
        ),
    )
    logger = SessionLogger.start(tmp_path)
    workflow = GuidedWorkflow((stage,), session_logger=logger)
    workflow.confirm_current_stage(("delay", "polarity"))
    logger.close()

    records = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    created = next(item for item in records if item["event"] == "guided_workflow_created")
    action = created["details"]["stages"][0]["actions"][0]
    assert action["key"] == "dsp.output3.delay_ms"
    assert action["desired_value"] == 4.2
    confirmed = next(item for item in records if item["event"] == "workflow_stage_confirmed")
    assert confirmed["details"]["confirmed_values"] == {
        "dsp.output3.delay_ms": 4.2,
        "dsp.output3.polarity": 180,
    }

def test_guided_workflow_accepts_deferred_stages_only_after_completion():
    initial = _stages()
    workflow = GuidedWorkflow(initial)
    with pytest.raises(RuntimeError, match="only be appended after completion"):
        workflow.append_stages((WorkflowStage(
            "rear-fill", "Rear fill",
            (WorkflowAction("rear", "rear.level", "rear_fill", "Set rear level", -15.0),),
        ),))

    for stage in initial:
        workflow.confirm_current_stage(tuple(
            action.action_id for action in workflow.pending_actions
        ))
        workflow.advance()
    assert workflow.is_complete

    deferred = WorkflowStage(
        "rear-fill", "Rear fill",
        (WorkflowAction("rear", "rear.level", "rear_fill", "Set rear level", -15.0),),
    )
    workflow.append_stages((deferred,))
    assert not workflow.is_complete
    assert workflow.current_stage.stage_id == "rear-fill"
    assert workflow.pending_actions == deferred.actions


def test_guided_workflow_rejects_duplicate_deferred_stage_or_action_ids():
    workflow = GuidedWorkflow(_stages())
    for _ in _stages():
        workflow.confirm_current_stage(tuple(
            action.action_id for action in workflow.pending_actions
        ))
        workflow.advance()
    duplicate_stage = WorkflowStage(
        "routing", "Duplicate stage",
        (WorkflowAction("new-action", "new.key", "dsp", "Set", 1),),
    )
    with pytest.raises(ValueError, match="stage IDs"):
        workflow.append_stages((duplicate_stage,))
    duplicate_action = WorkflowStage(
        "new-stage", "New stage",
        (WorkflowAction("route-cdt-r", "new.key", "dsp", "Set", 1),),
    )
    with pytest.raises(ValueError, match="action IDs"):
        workflow.append_stages((duplicate_action,))


def test_guided_workflow_round_trips_deferred_stages_and_history():
    initial = _stages()
    workflow = GuidedWorkflow(initial)
    for _ in initial:
        workflow.confirm_current_stage(tuple(
            action.action_id for action in workflow.pending_actions
        ))
        workflow.advance()
    deferred = WorkflowStage(
        "rear-fill", "Rear fill",
        (WorkflowAction("rear", "rear.level", "rear_fill", "Set rear level", -15.0),),
    )
    workflow.append_stages((deferred,))
    restored = GuidedWorkflow.from_dict(initial + (deferred,), workflow.to_dict())
    assert restored.current_stage.stage_id == "rear-fill"
    assert restored.journal == workflow.journal



def test_appended_guided_stages_log_full_instructions_and_values(tmp_path):
    import json
    from awave_phasealign.session_logging import SessionLogger

    initial = WorkflowStage(
        "front", "Front alignment",
        (WorkflowAction("front-done", "front.complete", "workflow", "Confirm front alignment", True),),
    )
    deferred = WorkflowStage(
        "rear-fill", "Rear fill",
        (WorkflowAction(
            "rear-level", "rear.output_5.target_relative_spl_db", "rear_fill",
            "Adjust rear acoustic level to the guided target", -15.0,
        ),),
    )
    logger = SessionLogger.start(tmp_path)
    workflow = GuidedWorkflow((initial,), session_logger=logger)
    workflow.confirm_current_stage(("front-done",))
    workflow.advance()
    workflow.append_stages((deferred,))
    logger.close()

    records = [
        json.loads(line)
        for line in logger.path.read_text(encoding="utf-8").splitlines()
    ]
    event = next(
        item for item in records
        if item["event"] == "guided_workflow_stages_appended"
    )
    assert event["details"]["stage_ids"] == ["rear-fill"]
    assert event["details"]["stages"] == [{
        "stage_id": "rear-fill",
        "title": "Rear fill",
        "actions": [{
            "action_id": "rear-level",
            "key": "rear.output_5.target_relative_spl_db",
            "category": "rear_fill",
            "instruction": "Adjust rear acoustic level to the guided target",
            "desired_value": -15.0,
        }],
    }]



def test_unchanged_auto_confirm_stage_advances_without_user_prompt_and_gates_capture():
    from awave_phasealign.guided_workflow import DSPConfigurationSnapshot

    stage = WorkflowStage(
        "known-route",
        "Previously confirmed route",
        (WorkflowAction("route", "routing.input", "routing", "Select LEFT", "left"),),
        auto_confirm_if_unchanged=True,
    )
    following = WorkflowStage(
        "measurement",
        "Measurement",
        (WorkflowAction("capture", "measurement.done", "measurement", "Capture", True),),
    )
    snapshot = DSPConfigurationSnapshot((("routing.input", "left"),))
    workflow = GuidedWorkflow((stage, following), confirmed_snapshot=snapshot)

    assert workflow.pending_actions == ()
    assert workflow.current_stage_confirmed
    workflow.advance()

    assert workflow.current_stage.stage_id == "measurement"
    assert workflow.journal[0].acknowledgement == "already_confirmed"
    assert workflow.journal[0].acknowledged_action_ids == ()
    workflow.require_stage_confirmation("known-route")


def test_auto_confirm_stage_does_not_skip_missing_or_changed_values():
    stage = WorkflowStage(
        "known-route",
        "Previously confirmed route",
        (WorkflowAction("route", "routing.input", "routing", "Select LEFT", "left"),),
        auto_confirm_if_unchanged=True,
    )
    workflow = GuidedWorkflow((stage,))
    assert not workflow.current_stage_confirmed
    with pytest.raises(RuntimeError, match="explicitly confirmed"):
        workflow.advance()

    from awave_phasealign.guided_workflow import DSPConfigurationSnapshot
    changed = GuidedWorkflow(
        (stage,),
        confirmed_snapshot=DSPConfigurationSnapshot((("routing.input", "right"),)),
    )
    assert len(changed.pending_actions) == 1
    assert not changed.current_stage_confirmed


def test_auto_confirm_acknowledgement_survives_workflow_restore():
    from awave_phasealign.guided_workflow import DSPConfigurationSnapshot

    stage = WorkflowStage(
        "known-route",
        "Previously confirmed route",
        (WorkflowAction("route", "routing.input", "routing", "Select LEFT", "left"),),
        auto_confirm_if_unchanged=True,
    )
    following = WorkflowStage(
        "measurement",
        "Measurement",
        (WorkflowAction("capture", "measurement.done", "measurement", "Capture", True),),
    )
    stages = (stage, following)
    workflow = GuidedWorkflow(
        stages,
        confirmed_snapshot=DSPConfigurationSnapshot((("routing.input", "left"),)),
    )
    workflow.advance()

    restored = GuidedWorkflow.from_dict(stages, workflow.to_dict())
    assert restored.current_stage.stage_id == "measurement"
    assert restored.journal[0].acknowledgement == "already_confirmed"
    restored.require_stage_confirmation("known-route")


def test_auto_confirm_journal_entry_is_rejected_for_non_auto_stage():
    stage = WorkflowStage(
        "route", "Route",
        (WorkflowAction("route-action", "routing.input", "routing", "Select LEFT", "left"),),
    )
    payload = {
        "schema_version": 1,
        "stage_ids": ["route"],
        "stage_index": 1,
        "confirmed_snapshot": [["routing.input", "left"]],
        "journal": [{
            "stage_id": "route",
            "acknowledged_action_ids": [],
            "changed_keys": [],
            "acknowledgement": "already_confirmed",
        }],
    }
    with pytest.raises(ValueError, match="does not match"):
        GuidedWorkflow.from_dict((stage,), payload)



def test_guided_workflow_can_attach_and_detach_a_runtime_session_logger():
    events = []

    class Logger:
        def event(self, name, **details):
            events.append((name, details))

    workflow = GuidedWorkflow(_stages())
    logger = Logger()
    workflow.set_session_logger(logger)
    workflow.confirm_current_stage(("route-cdt-r", "mute-others"))
    workflow.set_session_logger(None)

    assert events[0][0] == "guided_workflow_logger_attached"
    assert events[1][0] == "workflow_stage_confirmed"
    assert workflow._session_logger is None


def test_guided_workflow_rejects_invalid_runtime_logger():
    workflow = GuidedWorkflow(_stages())
    with pytest.raises(TypeError, match="event"):
        workflow.set_session_logger(object())
