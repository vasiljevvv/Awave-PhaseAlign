"""Safe construction helpers for new A10D measurement projects."""
from __future__ import annotations

from ..a10d_guided_plan import build_a10d_measurement_workflow_stages
from ..acoustic_crossover import AcousticCrossoverConfig, AcousticFilter
from ..guided_workflow import GuidedWorkflow


A10D_EMITTER_LABELS = (
    "CH1 · CDT ES-02A · левый",
    "CH2 · CDT ES-02A · правый · референс",
    "CH3 · Best Balance R6 · левый",
    "CH4 · Best Balance R6 · правый",
    "CH5 · Tonemix ICN-6MW · левый",
    "CH6 · Tonemix ICN-6MW · правый",
    "CH7 + CH8 · Recoil PW10D2 · сабвуфер",
)


def parse_acoustic_filter_entry(value: str) -> AcousticFilter | None:
    """Parse an explicit OFF or 'frequency; filter type; slope' declaration."""
    if not isinstance(value, str):
        raise TypeError("acoustic filter entry must be text")
    raw = value.strip()
    if raw.upper() == "OFF":
        return None
    parts = [part.strip() for part in raw.split(";")]
    if len(parts) != 3 or any(not part for part in parts):
        raise ValueError("enter OFF or 'frequency Hz; filter type; slope dB/oct'")
    try:
        frequency = float(parts[0])
        slope = float(parts[2])
    except ValueError as exc:
        raise ValueError("frequency and slope must be numeric") from exc
    return AcousticFilter(frequency, parts[1], slope)


def build_initial_workflow(entries: tuple[tuple[str, str], ...]) -> GuidedWorkflow:
    """Create the canonical workflow only from seven explicitly declared HPF/LPF pairs."""
    if not isinstance(entries, tuple) or len(entries) != 7:
        raise ValueError("exactly seven ordered emitter crossover rows are required")
    configurations = tuple(
        AcousticCrossoverConfig(
            hpf=parse_acoustic_filter_entry(hpf),
            lpf=parse_acoustic_filter_entry(lpf),
        )
        for hpf, lpf in entries
    )
    stages = build_a10d_measurement_workflow_stages(configurations)
    return GuidedWorkflow(stages)
