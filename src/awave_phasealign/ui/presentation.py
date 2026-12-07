"""Pure presentation data shared by the GUI and its tests."""
from __future__ import annotations

EMITTERS = (
    ("CDT ES-02A · левый", "CH1"),
    ("CDT ES-02A · правый reference", "CH2"),
    ("Best Balance R6 · передний левый", "CH3"),
    ("Best Balance R6 · передний правый", "CH4"),
    ("Tonemix ICN-6MW · тыл левый", "CH5"),
    ("Tonemix ICN-6MW · тыл правый", "CH6"),
    ("Recoil PW10D2 · сабвуфер", "CH7 + CH8"),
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
