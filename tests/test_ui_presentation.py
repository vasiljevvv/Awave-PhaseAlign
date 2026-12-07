from pathlib import Path

from awave_phasealign.ui.presentation import EMITTERS, project_summary


def test_emitter_map_matches_physical_a10d_channel_layout():
    assert tuple(channels for _name, channels in EMITTERS) == (
        "CH1", "CH2", "CH3", "CH4", "CH5", "CH6", "CH7 + CH8",
    )
    assert len(EMITTERS) == 7
    assert "правый reference" in EMITTERS[1][0]
    assert "сабвуфер" in EMITTERS[6][0]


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


def test_all_desktop_entrypoint_and_ui_modules_compile_without_qt_runtime():
    root = Path(__file__).resolve().parents[1]
    sources = [root / "src" / "awave_phasealign" / "__main__.py"]
    sources.extend(sorted((root / "src" / "awave_phasealign" / "ui").glob("*.py")))
    assert sources
    for source in sources:
        compile(source.read_text(encoding="utf-8"), str(source), "exec")
