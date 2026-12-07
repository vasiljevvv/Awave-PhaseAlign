"""Pure presentation data shared by the GUI and its tests."""
from __future__ import annotations

EMITTERS = (
    ("CDT ES-02A · левый", "Выход 1"),
    ("CDT ES-02A · правый reference", "Выход 2"),
    ("Best Balance R6 · передний левый", "Выход 3"),
    ("Best Balance R6 · передний правый", "Выход 4"),
    ("Tonemix ICN-6MW · тыл левый", "Выход 5"),
    ("Tonemix ICN-6MW · тыл правый", "Выход 6"),
    ("Recoil PW10D2 · сабвуфер", "Выходы 7 + 8 · одна физическая группа"),
)


def project_summary(project) -> dict[str, str | int]:
    workflow = project.workflow
    complete = workflow.is_complete
    return {
        "name": project.name,
        "sessions": len(project.sessions),
        "stage_count": len(workflow.stages),
        "confirmed_count": len(workflow.journal),
        "current_stage": "Завершено" if complete else workflow.current_stage.title,
    }
