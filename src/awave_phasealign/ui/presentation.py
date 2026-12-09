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



def response_plot_data(response, mode: str):
    """Return finite FRF data while preserving invalid-bin gaps as NaN."""
    import numpy as np

    if mode not in {"magnitude", "phase"}:
        raise ValueError("mode must be 'magnitude' or 'phase'")
    frequencies = np.asarray(response.frequencies_hz, dtype=float)
    values = np.asarray(
        response.magnitude_db if mode == "magnitude" else response.phase_deg,
        dtype=float,
    )
    valid = np.asarray(response.valid_bins, dtype=bool)
    if frequencies.ndim != 1 or values.shape != frequencies.shape or valid.shape != frequencies.shape:
        raise ValueError("FRF arrays must be one-dimensional and have matching shapes")
    valid &= np.isfinite(frequencies) & (frequencies > 0) & np.isfinite(values)
    x = frequencies.copy()
    y = np.full(values.shape, np.nan, dtype=float)
    y[valid] = values[valid]
    return x, y
