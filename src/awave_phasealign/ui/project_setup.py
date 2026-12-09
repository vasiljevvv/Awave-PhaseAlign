"""Safe construction helpers for new A10D measurement projects."""
from __future__ import annotations

from ..a10d_guided_plan import build_a10d_measurement_workflow_stages
from ..acoustic_crossover import AcousticCrossoverConfig, AcousticFilter
from ..guided_workflow import GuidedWorkflow, WorkflowAction, WorkflowStage
from ..global_optimizer import A10D_EMITTER_CHANNEL_GROUPS
from ..a10d_dsp_state import A10DDSPState, A10DEmitterDSPState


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


def build_initial_dsp_baseline_stage(
    entries: tuple[tuple[str, object, object], ...],
) -> WorkflowStage:
    """Create an explicit record of the seven real, user-entered DSP baselines."""
    if not isinstance(entries, tuple) or len(entries) != 7:
        raise ValueError("exactly seven physical-emitter DSP baseline rows are required")
    parsed = []
    for index, row in enumerate(entries):
        if not isinstance(row, tuple) or len(row) != 3:
            raise ValueError(f"DSP baseline row {index + 1} must contain delay, polarity and phase")
        raw_delay, raw_polarity, raw_phase = row
        try:
            delay = float(str(raw_delay).strip())
            if type(raw_polarity) is not int or type(raw_phase) is not int:
                raise ValueError("polarity and Phase Rotation must be explicitly selected")
            polarity = raw_polarity
            phase = raw_phase
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{A10D_EMITTER_LABELS[index]}: enter delay, select polarity and Phase Rotation"
            ) from exc
        parsed.append(A10DEmitterDSPState(delay, polarity, phase))

    actions = []
    for index, state in enumerate(parsed):
        for channel in A10D_EMITTER_CHANNEL_GROUPS[index]:
            actions.extend((
                WorkflowAction(
                    f"initial-dsp-output-{channel}-delay",
                    f"dsp.output_{channel}.delay_ms",
                    "dsp_snapshot",
                    f"Сверьте фактическую задержку CH{channel} с введённым значением {state.delay_ms:.3f} мс. Это запись текущей настройки, не команда изменить её.",
                    float(state.delay_ms),
                ),
                WorkflowAction(
                    f"initial-dsp-output-{channel}-polarity",
                    f"dsp.output_{channel}.polarity_deg",
                    "dsp_snapshot",
                    f"Сверьте фактическую полярность CH{channel}: {state.polarity_deg}°. Не переключайте её ради совпадения с формой записи.",
                    state.polarity_deg,
                ),
                WorkflowAction(
                    f"initial-dsp-output-{channel}-phase",
                    f"dsp.output_{channel}.phase_rotation_deg",
                    "dsp_snapshot",
                    f"Сверьте фактическую Phase Rotation CH{channel}: {state.phase_rotation_deg}°. Шаг A10D — 6°.",
                    state.phase_rotation_deg,
                ),
            ))
    return WorkflowStage(
        "confirm-initial-dsp-baseline",
        "Исходное состояние DSP Awave A10D",
        tuple(actions),
    )


def confirmed_dsp_state_from_workflow(workflow: GuidedWorkflow) -> A10DDSPState:
    """Restore a complete DSP state only after the baseline stage was acknowledged."""
    if not isinstance(workflow, GuidedWorkflow):
        raise TypeError("workflow must be a GuidedWorkflow")
    # The initial baseline is historical evidence: later confirmed DSP
    # adjustments legitimately replace some values in the live snapshot.
    workflow.require_stage_acknowledgement("confirm-initial-dsp-baseline")
    state = A10DDSPState.from_snapshot_values(
        workflow.confirmed_snapshot.as_dict(), user_confirmed=True,
    )
    return state.require_confirmed_complete()


def build_initial_workflow(
    entries: tuple[tuple[str, str], ...],
    *,
    dsp_baseline_entries: tuple[tuple[str, object, object], ...] | None = None,
) -> GuidedWorkflow:
    """Create the canonical workflow from explicit acoustic and optional DSP baselines."""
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
    if dsp_baseline_entries is not None:
        stages = (build_initial_dsp_baseline_stage(dsp_baseline_entries),) + stages
    return GuidedWorkflow(stages)
