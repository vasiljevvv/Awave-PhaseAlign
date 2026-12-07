from awave_phasealign.ui.presentation import EMITTERS, project_summary


def test_emitter_map_matches_physical_a10d_channel_layout():
    assert len(EMITTERS) == 7
    assert "правый reference" in EMITTERS[1][0]
    assert "Выходы 7 + 8" in EMITTERS[6][1]
    assert "одна физическая группа" in EMITTERS[6][1]


def test_project_summary_uses_persisted_workflow_state():
    class Workflow:
        is_complete = False
        stages = (object(), object(), object())
        journal = (object(),)
        current_stage = type("Stage", (), {"title": "Проверка акустики"})()

    project = type("Project", (), {"name": "UNI-S", "workflow": Workflow(), "sessions": (1, 2)})()
    assert project_summary(project) == {
        "name": "UNI-S", "sessions": 2, "stage_count": 3,
        "confirmed_count": 1, "current_stage": "Проверка акустики",
    }
