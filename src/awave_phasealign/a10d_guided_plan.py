"""Concrete, UI-independent setup instructions for the Awave A10D signal routes.

These plans describe the already-agreed measurement routing contract. They do
not assume that the DSP can be read or written by the application; every action
must be performed and acknowledged by the user.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .global_optimizer import (
    A10D_EMITTER_CHANNEL_GROUPS,
    A10D_REFERENCE_EMITTER_INDEX,
)
from .guided_workflow import GuidedWorkflow, WorkflowAction, WorkflowStage
from .summation_diagnostics import A10D_SUMMATION_GROUPS
from .rear_fill import DEFAULT_REAR_FILL_POLICY, RearFillPolicy
from .a10d_dsp_state import A10DDSPState
from .physical_delay import (
    PhysicalDelaySolution,
    derive_acoustic_delay_targets_from_sessions,
)

_PHYSICAL_DELAY_STAGE_ID = "apply-physical-arrival-delays"


def require_confirmed_physical_delay_baseline(workflow: GuidedWorkflow, current_state: A10DDSPState) -> None:
    """Require the confirmed seven-emitter microphone-delay stage to remain current."""
    if not isinstance(current_state, A10DDSPState):
        raise TypeError("current_state must be an A10DDSPState")
    current_state.require_confirmed_complete()
    if not isinstance(workflow, GuidedWorkflow):
        raise TypeError("workflow must contain confirmed physical-delay history")
    workflow.require_stage_confirmation(_PHYSICAL_DELAY_STAGE_ID)
    snapshot = workflow.confirmed_snapshot.as_dict()
    expected = current_state.to_snapshot_values()
    for channel in range(1, 9):
        key = f"dsp.output_{channel}.delay_ms"
        value = snapshot.get(key)
        if (key not in expected or isinstance(value, bool)
                or not isinstance(value, (int, float)) or not math.isfinite(value)
                or not math.isclose(float(value), float(expected[key]), rel_tol=0.0, abs_tol=1e-9)):
            raise RuntimeError("current DSP delays no longer match the confirmed seven-emitter physical baseline")
    if snapshot.get("alignment.physical_delay_measurements") != "all_seven_emitters_microphone_arrivals_confirmed":
        raise RuntimeError("seven-emitter microphone arrival measurements have not been confirmed")




# Physical emitter order: CDT-L, CDT-R, front R6-L/R, rear Tonemix-L/R, sub.
_EMITTER_NAMES = (
    "CDT ES-02A — левый",
    "CDT ES-02A — правый (референс)",
    "Best Balance R6 — левый",
    "Best Balance R6 — правый",
    "Tonemix ICN-6MW — левый",
    "Tonemix ICN-6MW — правый",
    "Recoil PW10D2 — сабвуфер (выходы 7+8)",
)
_INDIVIDUAL_INPUTS = ("left", "right", "left", "left", "left", "left", "left")
_GROUP_INPUTS = {
    "cdt_stereo": "both",
    "front_midbass_stereo": "left",
    "rear_midbass_stereo": "left",
    "subwoofer_plus_front_midbass": "left",
    "front_midbass_plus_cdt": "both",
}
_GROUP_TITLES = {
    "cdt_stereo": "Суммарное измерение пары CDT",
    "front_midbass_stereo": "Суммарное измерение передних мидбасов R6",
    "rear_midbass_stereo": "Суммарное измерение тыловых мидбасов Tonemix",
    "subwoofer_plus_front_midbass": "Суммарное измерение сабвуфера и передних R6",
    "front_midbass_plus_cdt": "Суммарное измерение передней полосы: CDT + R6",
}


def _route_actions(stage_prefix: str, active_emitters: Iterable[int], input_channel: str):
    active = set(active_emitters)
    if any(type(index) is not int or not 0 <= index < 7 for index in active):
        raise ValueError("active emitter indices must be integers from 0 through 6")
    if input_channel not in {"left", "right", "both"}:
        raise ValueError("input_channel must be left, right or both")

    # Output 2 remains routed for the right-channel acoustic reference markers.
    # When it is not part of the sweep group, the sweep is on the left input and
    # therefore does not excite it.
    enabled_outputs = {
        channel
        for index in active
        for channel in A10D_EMITTER_CHANNEL_GROUPS[index]
    }
    enabled_outputs.add(2)
    actions = [
        WorkflowAction(
            f"{stage_prefix}-playback-input",
            f"routing.playback_input",
            "routing",
            (
                "Настройте матрицу DSP: тестовый сигнал должен поступать "
                f"с {input_channel.upper()} входа"
                if input_channel != "both"
                else "Настройте матрицу DSP: одинаковый тестовый сигнал должен поступать одновременно с LEFT и RIGHT входов"
            ),
            input_channel,
        ),
        WorkflowAction(
            f"{stage_prefix}-reference-path",
            "routing.reference_marker",
            "routing",
            "Сохраните путь референса: RIGHT-вход → выход 2 → правый CDT ES-02A. Он воспроизводит оба акустических маркера",
            "right_input_to_output_2",
        ),
    ]
    for channel in range(1, 9):
        enabled = channel in enabled_outputs
        actions.append(WorkflowAction(
            f"{stage_prefix}-output-{channel}",
            f"routing.output_{channel}.enabled",
            "routing",
            (
                f"Оставьте выход DSP {channel} включённым для текущего измерения"
                if enabled
                else f"Не направляйте тестовый сигнал на выход DSP {channel} во время текущего измерения"
            ),
            enabled,
        ))
    if 7 in enabled_outputs or 8 in enabled_outputs:
        # The subwoofer is one physical emitter and must use the linked output pair.
        if not {7, 8}.issubset(enabled_outputs):
            raise RuntimeError("subwoofer routing must enable linked outputs 7 and 8 together")
    return tuple(actions)


def build_individual_routing_stage(emitter_index: int) -> WorkflowStage:
    """Create the required routing instructions for one physical emitter."""
    if type(emitter_index) is not int or not 0 <= emitter_index < 7:
        raise ValueError("emitter_index must be an integer from 0 through 6")
    channels = A10D_EMITTER_CHANNEL_GROUPS[emitter_index]
    title = _EMITTER_NAMES[emitter_index]
    actions = list(_route_actions(
        f"individual-{emitter_index}",
        (emitter_index,),
        _INDIVIDUAL_INPUTS[emitter_index],
    ))
    actions.append(WorkflowAction(
        f"individual-{emitter_index}-verify-speaker",
        f"routing.emitter_{emitter_index}.identity",
        "routing",
        f"Проверьте физическое соответствие: {_EMITTER_NAMES[emitter_index]} подключён к выходу(ам) DSP {', '.join(map(str, channels))}",
        title,
    ))
    return WorkflowStage(
        f"route-individual-emitter-{emitter_index}",
        f"Маршрутизация: {title}",
        tuple(actions),
        auto_confirm_if_unchanged=True,
    )


def build_group_routing_stage(group_name: str) -> WorkflowStage:
    """Create routing instructions for a supported simultaneous group capture."""
    definitions = dict(A10D_SUMMATION_GROUPS)
    if group_name not in definitions:
        raise ValueError(f"unsupported A10D measurement group: {group_name}")
    emitter_indices = definitions[group_name]
    actions = list(_route_actions(
        f"group-{group_name}", emitter_indices, _GROUP_INPUTS[group_name]
    ))
    names = ", ".join(_EMITTER_NAMES[index] for index in emitter_indices)
    actions.append(WorkflowAction(
        f"group-{group_name}-verify-members",
        f"routing.group_{group_name}.members",
        "routing",
        f"Убедитесь, что одновременно активны только участники группы: {names}. Выход 2 также остаётся для референсных маркеров",
        ",".join(str(index) for index in emitter_indices),
    ))
    return WorkflowStage(
        f"route-group-{group_name}",
        _GROUP_TITLES[group_name],
        tuple(actions),
        auto_confirm_if_unchanged=True,
    )


def build_dsp_adjustment_stage(recommendations, current_state: A10DDSPState, *, workflow: GuidedWorkflow) -> WorkflowStage:
    """Compose measured alignment corrections with the confirmed absolute DSP baseline.

    FRFs already contain the current DSP settings. Optimizer delays and phase
    controls are therefore corrections, not absolute settings. The returned
    workflow actions are absolute target values after composing each correction
    with the confirmed user-entered baseline.
    """
    if not isinstance(current_state, A10DDSPState):
        raise TypeError("current_state must be an A10DDSPState")
    require_confirmed_physical_delay_baseline(workflow, current_state)
    source_fingerprint = getattr(recommendations, "source_dsp_state_fingerprint", None)
    if (not isinstance(source_fingerprint, str) or not source_fingerprint.strip()
            or source_fingerprint != current_state.fingerprint()):
        raise RuntimeError(
            "optimizer measurements were not captured with the currently confirmed DSP state"
        )
    current = current_state.as_emitter_dict()

    emitters = getattr(recommendations, "emitters", None)
    if not isinstance(emitters, tuple) or len(emitters) != 7:
        raise ValueError("recommendations must contain exactly seven ordered emitter results")
    alignment_scope = getattr(recommendations, "alignment_scope", "all_emitters")
    if alignment_scope not in {"all_emitters", "front_stage"}:
        raise ValueError("unsupported optimizer alignment scope")
    excluded_rear = {4, 5} if alignment_scope == "front_stage" else set()
    actions = []
    seen_channels: set[int] = set()
    # Surface continuous overlap diagnostics in the same guided stage as the
    # candidate settings. They are evidence about spectral coupling, not a
    # confidence probability and deliberately have no arbitrary pass threshold.
    if all(
        hasattr(item, "reference_overlap_strength")
        and hasattr(item, "overlap_bin_count")
        for item in emitters
    ):
        has_direct_overlap = all(
            hasattr(item, "direct_reference_overlap_low_hz")
            and hasattr(item, "direct_reference_overlap_high_hz")
            and hasattr(item, "direct_reference_overlap_span_octaves")
            for item in emitters
        )
        diagnostic_lines = []
        for index, item in enumerate(emitters):
            strength = getattr(item, "reference_overlap_strength")
            count = getattr(item, "overlap_bin_count")
            if (isinstance(strength, bool)
                    or not isinstance(strength, (int, float))
                    or not math.isfinite(strength)
                    or not 0.0 <= strength <= 1.0
                    or type(count) is not int or count < 0):
                raise ValueError(f"invalid overlap diagnostic for emitter {index}")
            line = f"{_EMITTER_NAMES[index]}: strength={strength:.6g}, bins={count}"
            if has_direct_overlap:
                low = getattr(item, "direct_reference_overlap_low_hz")
                high = getattr(item, "direct_reference_overlap_high_hz")
                span = getattr(item, "direct_reference_overlap_span_octaves")
                if low is None and high is None and span is None:
                    line += ", прямого overlap с правым CDT нет"
                elif any(value is None for value in (low, high, span)):
                    raise ValueError(f"invalid direct overlap diagnostic for emitter {index}")
                elif any(
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in (low, high, span)
                ) or low <= 0 or high <= low or span < 0:
                    raise ValueError(f"invalid direct overlap diagnostic for emitter {index}")
                else:
                    line += f", direct_ref={low:.1f}–{high:.1f} Hz ({span:.2f} oct)"
            diagnostic_lines.append(line)
        actions.append(WorkflowAction(
            "dsp-reference-overlap-diagnostic",
            "dsp.reference_overlap_diagnostic_acknowledgement",
            "diagnostic",
            "Диагностика спектральной связи с правым CDT (reference_overlap_strength, 0…1; bins — число валидных overlap-частот):\n"
            + "\n".join(diagnostic_lines)
            + "\nМетрика не является вероятностью достоверности и не имеет универсального порога допуска. Низкое значение означает, что связь по измеренным спектральным вкладам слабая, даже если граф overlap формально связен. Перед ручным применением оцените исходные FRF и подтвердите результат повторными измерениями.",
            "overlap_diagnostics_reviewed",
        ))
    common_offset = getattr(recommendations, "common_delay_offset_ms", 0.0)
    if (isinstance(common_offset, bool)
            or not isinstance(common_offset, (int, float))
            or not math.isfinite(common_offset)
            or not math.isclose(float(common_offset), 0.0, rel_tol=0.0, abs_tol=1e-12)):
        raise ValueError("phase optimization cannot alter delays after the physical baseline is confirmed")

    def add_if_changed(channel: int, field: str, desired, previous, instruction: str) -> None:
        if isinstance(desired, (int, float)) and not isinstance(desired, bool):
            unchanged = math.isclose(float(desired), float(previous), rel_tol=0.0, abs_tol=1e-9)
        else:
            unchanged = desired == previous
        if not unchanged:
            actions.append(WorkflowAction(
                f"dsp-output-{channel}-{field}",
                f"dsp.output_{channel}.{field}",
                "dsp",
                instruction,
                desired,
            ))

    for index, result in enumerate(emitters):
        expected_channels = A10D_EMITTER_CHANNEL_GROUPS[index]
        if tuple(getattr(result, "channel_group", ())) != expected_channels:
            raise ValueError("optimizer emitter order/channel groups do not match A10D physical outputs")
        baseline = current[index]
        if index == A10D_REFERENCE_EMITTER_INDEX:
            if not getattr(result, "is_reference", False):
                raise ValueError("output 2 must remain the fixed right-CDT reference")
            correction = getattr(result, "delay_ms", None)
            if (isinstance(correction, bool)
                    or not isinstance(correction, (int, float))
                    or not math.isfinite(correction)
                    or not 0.0 <= correction <= 15.0
                    or not math.isclose(correction, common_offset, rel_tol=0.0, abs_tol=1e-9)):
                raise ValueError("reference delay must equal the optimizer common offset for the right-CDT reference")
            target_delay = baseline.delay_ms
            if target_delay > 15.0 + 1e-9:
                raise ValueError("common delay correction would exceed the A10D 15 ms reference limit")
            add_if_changed(
                2, "delay_ms", min(15.0, target_delay), baseline.delay_ms,
                f"Задержка выхода 2 (правый CDT, акустический референс) остаётся без изменения: {target_delay:.3f} мс. Полярность и Phase Rotation референса не меняйте.",
            )
            continue
        if index in excluded_rear:
            if getattr(result, "optimized", False):
                raise ValueError("rear emitters must not be optimized in front_stage scope")
            continue
        if getattr(result, "is_reference", False):
            raise ValueError("only the right CDT on output 2 may be marked as reference")
        if not getattr(result, "optimized", False):
            raise ValueError(
                f"optimizer did not produce a valid alignment candidate for emitter {index}"
            )
        delay_correction = getattr(result, "delay_ms", None)
        phase_correction = getattr(result, "phase_rotation_deg", None)
        polarity_correction = getattr(result, "polarity_inverted", None)
        if (isinstance(delay_correction, bool)
                or not isinstance(delay_correction, (int, float))
                or not math.isfinite(delay_correction)
                or not math.isclose(float(delay_correction), 0.0, rel_tol=0.0, abs_tol=1e-12)):
            raise ValueError(f"delay correction for emitter {index} is locked; only phase/polarity optimization is permitted")
        if (type(phase_correction) is not int
                or not 0 <= phase_correction <= 360
                or phase_correction % 6):
            raise ValueError(f"invalid A10D Phase Rotation correction for emitter {index}: expected 0..360 in 6-degree steps")
        if not isinstance(polarity_correction, bool):
            raise ValueError(f"invalid polarity correction for emitter {index}")

        target_delay = baseline.delay_ms
        if target_delay > 15.0 + 1e-9:
            raise ValueError(
                f"composed delay for emitter {index} exceeds the A10D 15 ms limit "
                f"({baseline.delay_ms:.3f} + {delay_correction:.3f} ms)"
            )
        baseline_net_phase = (
            baseline.phase_rotation_deg + baseline.polarity_deg
        ) % 360
        correction_net_phase = (
            phase_correction + (180 if polarity_correction else 0)
        ) % 360
        target_net_phase = (baseline_net_phase + correction_net_phase) % 360
        target_polarity = 180 if target_net_phase >= 180 else 0
        target_rotation = int(target_net_phase - target_polarity)
        for channel in expected_channels:
            if channel in seen_channels:
                raise ValueError("optimizer result contains duplicate DSP output channels")
            seen_channels.add(channel)
            add_if_changed(
                channel, "delay_ms", min(15.0, target_delay), baseline.delay_ms,
                f"Сохраните физически рассчитанную задержку выхода {channel}: {target_delay:.3f} мс. Временная поправка на этом этапе запрещена. Кроссоверы и PEQ не меняйте.",
            )
            if target_net_phase != baseline_net_phase:
                add_if_changed(
                    channel, "polarity_deg", target_polarity, baseline.polarity_deg,
                    f"Вручную установите итоговую полярность выхода {channel}: {target_polarity}°. Значение рассчитано с учётом исходной полярности и Phase Rotation.",
                )
                add_if_changed(
                    channel, "phase_rotation_deg", target_rotation, baseline.phase_rotation_deg,
                    f"Вручную установите итоговый Phase Rotation выхода {channel}: {target_rotation}° (шаг 6°). Значение рассчитано с учётом исходной настройки и поправки оптимизатора.",
                )
    expected_channels = {1, 3, 4, 7, 8} if alignment_scope == "front_stage" else {1, 3, 4, 5, 6, 7, 8}
    if seen_channels != expected_channels:
        raise ValueError("optimizer result does not cover the expected A10D outputs for its alignment scope")
    if alignment_scope == "front_stage":
        actions.append(WorkflowAction(
            "dsp-rear-fill-separate-stage",
            "optimizer.rear_emitters.front_stage_weight",
            "optimizer_policy",
            "Выходы 5 и 6 намеренно исключены из согласования передней сцены. Их настройка выполняется отдельно на необязательном этапе rear fill после завершения фронта.",
            0.0,
        ))
    if not getattr(recommendations, "converged", True):
        actions.insert(0, WorkflowAction(
            "dsp-optimizer-convergence-warning",
            "dsp.optimizer_convergence_acknowledgement",
            "warning",
            "ВНИМАНИЕ: оптимизатор остановился до подтверждения сходимости. Значения являются предварительным кандидатом; проверьте повторными измерениями и не считайте их доказанным оптимумом",
            "non_converged_candidate_acknowledged",
        ))
    if not getattr(recommendations, "phase_model_verified", False):
        actions.insert(0, WorkflowAction(
            "dsp-phase-model-warning",
            "dsp.phase_model_acknowledgement",
            "warning",
            "ВНИМАНИЕ: модель Phase Rotation пока не подтверждена измерениями на реальном Awave A10D. Оптимизатор использует локальный поиск и не гарантирует глобальный оптимум. Внесите значения вручную только как проверяемую рекомендацию; после настройки обязательны повторные измерения",
            "provisional_model_acknowledged",
        ))
    return WorkflowStage(
        "apply-alignment-recommendations",
        "Фазовое согласование без изменения физических задержек",
        tuple(actions),
    )



def build_rigid_front_subwoofer_adjustment_stage(
    recommendations,
    current_state: A10DDSPState,
    *, workflow: GuidedWorkflow,
) -> WorkflowStage:
    """Translate a rigid front-block/subwoofer delay candidate into DSP values.

    The physical-delay stage is authoritative. This follow-up confirms the
    measurement topology only; it cannot move the front block or subwoofer.
    """
    from .rigid_group_delay import RigidGroupDelayResult

    if not isinstance(recommendations, RigidGroupDelayResult):
        raise TypeError("recommendations must be a RigidGroupDelayResult")
    if not isinstance(current_state, A10DDSPState):
        raise TypeError("current_state must be an A10DDSPState")
    require_confirmed_physical_delay_baseline(workflow, current_state)
    if recommendations.alignment_scope != "front_subwoofer_rigid":
        raise ValueError("recommendations must use front_subwoofer_rigid scope")
    if recommendations.source_dsp_state_fingerprint != current_state.fingerprint():
        raise ValueError("rigid delay recommendation was calculated from a different DSP baseline")
    if not recommendations.phase_repeatability_was_supplied:
        raise ValueError("rigid delay recommendations require measured phase-repeatability weights")
    if (len(recommendations.delay_shifts_ms) != 7
            or len(recommendations.target_delays_ms) != 7):
        raise ValueError("rigid delay result must contain seven physical-emitter values")
    shifts = recommendations.delay_shifts_ms
    targets = recommendations.target_delays_ms
    if any(not math.isfinite(value) for value in (*shifts, *targets)):
        raise ValueError("rigid delay result contains non-finite values")
    if (recommendations.objective_emitter_indices != (2, 3, 6)
            or recommendations.front_block_emitter_indices != (0, 1, 2, 3)
            or recommendations.subwoofer_emitter_indices != (6,)):
        raise ValueError("rigid delay result does not match the approved R6/subwoofer groups")
    if (not math.isclose(shifts[0], recommendations.front_block_shift_ms, rel_tol=0.0, abs_tol=1e-9)
            or not math.isclose(shifts[6], recommendations.subwoofer_shift_ms, rel_tol=0.0, abs_tol=1e-9)):
        raise ValueError("rigid delay result summary does not match per-emitter shifts")
    if len(set(round(value, 9) for value in shifts[:4])) != 1:
        raise ValueError("CDT and R6 must retain one identical rigid front-block shift")
    if any(not math.isclose(float(value), 0.0, rel_tol=0.0, abs_tol=1e-12) for value in shifts):
        raise ValueError("front/subwoofer delay corrections are locked after physical baseline confirmation")
    current = current_state.as_emitter_dict()
    expected_targets = tuple(
        current[index].delay_ms + shifts[index] for index in range(7)
    )
    if any(
        not math.isclose(targets[index], expected_targets[index], rel_tol=0.0, abs_tol=1e-8)
        for index in range(7)
    ):
        raise ValueError("rigid delay targets do not match the confirmed DSP baseline plus shifts")
    actions = []
    output_groups = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))

    def format_delay(value: float) -> str:
        return f"{value:.6f}".rstrip("0").rstrip(".")
    for index in (0, 1, 2, 3, 6):
        target = targets[index]
        if not 0.0 <= target <= 15.0:
            raise ValueError(f"target delay for physical emitter {index} is outside A10D 0..15 ms")
        for channel in output_groups[index]:
            previous = current[index].delay_ms
            if math.isclose(target, previous, rel_tol=0.0, abs_tol=1e-9):
                continue
            if index == 6:
                instruction = (
                    f"Установите одинаковую задержку {format_delay(target)} мс на выходах 7 и 8 "
                    f"(один сабвуфер). Исходное значение {format_delay(previous)} мс."
                )
            else:
                instruction = (
                    f"Установите задержку {format_delay(target)} мс на выходе {channel}. "
                    f"Этот выход входит в единый передний блок CDT + R6; "
                    f"общая поправка блока {shifts[index]:+.6f} мс, исходное значение {format_delay(previous)} мс."
                )
            actions.append(WorkflowAction(
                f"dsp-output-{channel}-rigid-delay",
                f"dsp.output_{channel}.delay_ms",
                "dsp",
                instruction + " Не меняйте полярность, Phase Rotation, кроссоверы и PEQ на этом этапе.",
                float(target),
            ))
    if not actions:
        actions.append(WorkflowAction(
            "dsp-rigid-delay-no-change",
            "dsp.front_subwoofer.delay_review",
            "verification",
            "Оптимизатор не нашёл улучшения, требующего изменения задержек. Оставьте текущие значения и выполните контрольное измерение суммы R6 + сабвуфер.",
            "no_delay_change",
        ))
    actions.append(WorkflowAction(
        "dsp-rigid-delay-review",
        "dsp.front_subwoofer.rigid_block_review",
        "verification",
        "Проверьте, что CDT на выходах 1–2 и R6 на выходах 3–4 получили одинаковую поправку, сабвуфер на выходах 7–8 — свою общую поправку, а Tonemix на выходах 5–6 не изменился. Затем повторите измерение басовой суммы.",
        "rigid_front_and_subwoofer_settings_reviewed",
    ))
    return WorkflowStage(
        "apply-rigid-front-subwoofer-delay",
        "Контроль суммы фронт + сабвуфер без изменения задержек",
        tuple(actions),
    )


def build_rear_pair_adjustment_stage(recommendations, current_state: A10DDSPState, *, workflow: GuidedWorkflow) -> WorkflowStage:
    """Validate a rear-pair measurement without changing physical delays."""
    from .rear_pair_delay import RearPairDelayResult

    if not isinstance(recommendations, RearPairDelayResult):
        raise TypeError("recommendations must be a RearPairDelayResult")
    if not isinstance(current_state, A10DDSPState):
        raise TypeError("current_state must be an A10DDSPState")
    require_confirmed_physical_delay_baseline(workflow, current_state)
    if recommendations.alignment_scope != "rear_pair_isolated":
        raise ValueError("recommendations must use rear_pair_isolated scope")
    if recommendations.source_dsp_state_fingerprint != current_state.fingerprint():
        raise ValueError("rear-pair recommendation was calculated from a different DSP baseline")
    if not recommendations.phase_repeatability_was_supplied:
        raise ValueError("rear-pair recommendations require measured phase-repeatability weights")
    if recommendations.objective_emitter_indices != (4, 5):
        raise ValueError("rear-pair objective must contain only Tonemix L/R")
    if len(recommendations.delay_shifts_ms) != 7 or len(recommendations.target_delays_ms) != 7:
        raise ValueError("rear-pair result must contain seven physical-emitter values")
    if any(not math.isfinite(v) for v in (*recommendations.delay_shifts_ms, *recommendations.target_delays_ms)):
        raise ValueError("rear-pair result contains non-finite values")
    if any(not math.isclose(float(value), 0.0, rel_tol=0.0, abs_tol=1e-12) for value in recommendations.delay_shifts_ms):
        raise ValueError("rear-pair delay corrections are locked after physical baseline confirmation")
    current = current_state.as_emitter_dict()
    for i in range(7):
        expected = current[i].delay_ms + recommendations.delay_shifts_ms[i]
        if not math.isclose(recommendations.target_delays_ms[i], expected, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("rear-pair target delays do not match confirmed DSP baseline plus shifts")
        if not 0.0 <= expected <= 15.0:
            raise ValueError("rear-pair target delay is outside A10D 0..15 ms")
    actions = []
    for index, channel in ((4, 5), (5, 6)):
        target = recommendations.target_delays_ms[index]
        previous = current[index].delay_ms
        if not math.isclose(target, previous, rel_tol=0.0, abs_tol=1e-9):
            actions.append(WorkflowAction(
                f"dsp-output-{channel}-rear-pair-delay",
                f"dsp.output_{channel}.delay_ms",
                "dsp",
                f"Установите итоговую задержку выхода DSP {channel} (Tonemix {'левый' if index == 4 else 'правый'}): {target:.6f} мс. Исходное подтверждённое значение {previous:.6f} мс; поправка {recommendations.delay_shifts_ms[index]:+.6f} мс. Переднюю сцену, сабвуфер, полярность и Phase Rotation не меняйте.",
                float(target),
            ))
    if not actions:
        actions.append(WorkflowAction(
            "dsp-rear-pair-no-delay-change", "dsp.rear_pair.delay_review", "verification",
            "Для тыловой пары не найдено улучшения, требующего изменения задержек. Сохраните текущие значения и выполните контрольную сумму Tonemix L/R.",
            "no_delay_change",
        ))
    actions.append(WorkflowAction(
        "dsp-rear-pair-isolation-review", "dsp.rear_pair.isolation_review", "verification",
        "Проверьте, что изменялись только выходы 5 и/или 6. Задержки CDT 1–2, передних R6 3–4 и сабвуфера 7–8 должны остаться без изменений. Этап предварительный; итоговое решение принимает глобальная проверка всех семи излучателей.",
        "rear_pair_isolation_confirmed",
    ))
    return WorkflowStage(
        "apply-rear-pair-delay",
        "Контроль фазовой суммы тыловой пары Tonemix без изменения задержек",
        tuple(actions),
    )


def build_acoustic_crossover_metadata_stage(configurations) -> WorkflowStage:
    """Store the existing acoustic HPF/LPF baseline as one reviewable record.

    All fourteen filter fields remain explicit in the serialized snapshot;
    they are metadata, not fourteen independent DSP operations.
    """
    from .acoustic_crossover import AcousticCrossoverConfig
    import json

    if not isinstance(configurations, tuple) or len(configurations) != 7:
        raise ValueError("exactly seven ordered acoustic crossover configurations are required")
    if any(not isinstance(item, AcousticCrossoverConfig) for item in configurations):
        raise TypeError("every emitter requires an AcousticCrossoverConfig")

    def serialize_filter(descriptor):
        if descriptor is None:
            return "OFF"
        return {
            "frequency_hz": float(descriptor.frequency_hz),
            "filter_type": descriptor.filter_type.strip(),
            "slope_db_oct": float(descriptor.slope_db_oct),
        }

    snapshot = [
        {
            "emitter_index": index,
            "emitter": _EMITTER_NAMES[index],
            "hpf": serialize_filter(config.hpf),
            "lpf": serialize_filter(config.lpf),
        }
        for index, config in enumerate(configurations)
    ]
    value = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return WorkflowStage(
        "record-acoustic-crossover-baseline",
        "Фиксация существующих акустических кроссоверов",
        (
            WorkflowAction(
                "acoustic-crossover-baseline",
                "acoustic_crossover.baseline",
                "acoustic_crossover_metadata",
                "Проверьте единый снимок HPF/LPF всех семи излучателей. В нём сохранены частота, тип и крутизна каждого установленного фильтра; OFF явно отмечает отсутствие фильтра. Это запись существующей акустики, не команда на изменение DSP.",
                value,
            ),
        ),
        auto_confirm_if_unchanged=True,
    )


@dataclass(frozen=True)
class A10DAlignmentPhase:
    """One ordered alignment pass; pair results remain provisional until global pass."""

    phase_id: str
    title: str
    kind: str
    emitter_indices: tuple[int, ...]
    reference_emitter_index: int = 1
    provisional: bool = True
    # Delay groups are rigidly shifted together; they may include a marker
    # emitter that is outside the acoustic objective group.
    adjustable_delay_groups: tuple[tuple[int, ...], ...] | None = None
    reference_marker_moves_with_front: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.phase_id, str) or not self.phase_id.strip():
            raise ValueError("phase_id must be a non-empty string")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("phase title must be a non-empty string")
        if self.kind not in {"stereo_pair", "single_emitter", "system_group", "global_system", "global_front_system"}:
            raise ValueError("unsupported alignment phase kind")
        if not isinstance(self.emitter_indices, tuple) or not self.emitter_indices:
            raise ValueError("emitter_indices must be a non-empty tuple")
        if any(type(index) is not int or not 0 <= index < 7 for index in self.emitter_indices):
            raise ValueError("emitter indices must be integers from 0 through 6")
        if len(set(self.emitter_indices)) != len(self.emitter_indices):
            raise ValueError("emitter indices must be unique")
        if type(self.reference_emitter_index) is not int or self.reference_emitter_index != 1:
            raise ValueError("the right CDT on output 2 is the fixed acoustic reference")
        if not isinstance(self.provisional, bool):
            raise TypeError("provisional must be boolean")
        if self.kind == "stereo_pair" and len(self.emitter_indices) != 2:
            raise ValueError("stereo-pair phases must contain exactly two emitters")
        if self.kind == "single_emitter" and self.emitter_indices != (6,):
            raise ValueError("the subwoofer is the only single-emitter phase")
        if self.kind == "system_group" and self.emitter_indices not in {
            (0, 1, 2, 3), (2, 3, 6),
        }:
            raise ValueError(
                "system groups must be the front stage (0,1,2,3) or bass objective (2,3,6)"
            )
        if self.kind == "global_system" and self.emitter_indices != tuple(range(7)):
            raise ValueError("the global phase must include all seven physical emitters")
        if self.kind == "global_front_system" and self.emitter_indices != (0, 1, 2, 3, 6):
            raise ValueError("the final front-stage phase must include CDT, front R6 and subwoofer only")
        if not isinstance(self.reference_marker_moves_with_front, bool):
            raise TypeError("reference_marker_moves_with_front must be boolean")
        groups = self.adjustable_delay_groups
        if groups is None:
            groups = tuple(
                (index,) for index in self.emitter_indices
                if index != self.reference_emitter_index
            )
            object.__setattr__(self, "adjustable_delay_groups", groups)
        if not isinstance(groups, tuple) or not groups:
            raise ValueError("adjustable_delay_groups must be a non-empty tuple of groups")
        flattened = []
        for group in groups:
            if not isinstance(group, tuple) or not group:
                raise ValueError("each adjustable delay group must be a non-empty tuple")
            if any(type(index) is not int or not 0 <= index < 7 for index in group):
                raise ValueError("adjustable delay group indices must be integers from 0 through 6")
            if len(set(group)) != len(group):
                raise ValueError("indices within an adjustable delay group must be unique")
            flattened.extend(group)
        if len(set(flattened)) != len(flattened):
            raise ValueError("an emitter cannot belong to multiple adjustable delay groups")
        if self.reference_marker_moves_with_front:
            if (self.phase_id != "front-subwoofer-integration"
                    or (0, 1, 2, 3) not in groups
                    or self.reference_emitter_index not in (0, 1, 2, 3)):
                raise ValueError(
                    "reference marker may move only as part of the complete front block in the front/subwoofer phase"
                )
        elif self.reference_emitter_index in flattened:
            raise ValueError("the reference marker may move only as part of the complete front block")
        is_final_global = self.kind in {"global_system", "global_front_system"}
        if self.provisional == is_final_global:
            raise ValueError("only the final global phase may produce non-provisional settings")


def build_a10d_alignment_sequence() -> tuple[A10DAlignmentPhase, ...]:
    """Return the ordered front/sub alignment sequence; rear fill is separate.

    Rear Tonemix outputs are not a front-stage tuning pair. They retain their
    physical baseline and are excluded from every front-stage objective.
    """
    return (
        A10DAlignmentPhase(
            "cdt-stereo-pair", "Согласование CDT ES-02A между собой",
            "stereo_pair", (0, 1),
        ),
        A10DAlignmentPhase(
            "front-midbass-stereo-pair", "Согласование передней пары Best Balance R6",
            "stereo_pair", (2, 3),
        ),
        A10DAlignmentPhase(
            "front-cdt-midbass-integration", "Согласование передней сцены: CDT + R6",
            "system_group", (0, 1, 2, 3),
        ),
        A10DAlignmentPhase(
            "front-subwoofer-integration", "Согласование переднего фронта с сабвуфером Recoil PW10D2",
            "system_group", (2, 3, 6),
            adjustable_delay_groups=((0, 1, 2, 3), (6,)),
            reference_marker_moves_with_front=True,
        ),
        A10DAlignmentPhase(
            "global-front-subwoofer-refinement", "Итоговая оптимизация фронта и сабвуфера",
            "global_front_system", (0, 1, 2, 3, 6), provisional=False,
        ),
    )


def build_a10d_measurement_workflow_stages(
    acoustic_crossover_configurations,
    *,
    include_group_measurements: bool = True,
) -> tuple[WorkflowStage, ...]:
    """Build the canonical, ordered manual setup plan for A10D measurements.

    The sequence records the existing acoustic crossovers, then walks through
    all seven individual routes and the four front/subwoofer summation groups.
    Rear-fill group routing is deliberately deferred until final
    front/subwoofer validation; use build_final_rear_fill_routing_stage then.
    """
    if not isinstance(include_group_measurements, bool):
        raise TypeError("include_group_measurements must be boolean")
    stages = [build_acoustic_crossover_metadata_stage(
        acoustic_crossover_configurations
    )]
    stages.extend(build_individual_routing_stage(index) for index in range(7))
    if include_group_measurements:
        stages.extend(
            build_group_routing_stage(group_name)
            for group_name in (
                "cdt_stereo",
                "front_midbass_stereo",
                "front_midbass_plus_cdt",
                "subwoofer_plus_front_midbass",
            )
        )
    return tuple(stages)



def build_front_subwoofer_final_validation_stage(
    current_state: A10DDSPState,
) -> WorkflowStage:
    """Create a final validation gate tied to the exact confirmed DSP state."""
    if not isinstance(current_state, A10DDSPState):
        raise TypeError("current_state must be an A10DDSPState")
    current_state.require_confirmed_complete()
    return WorkflowStage(
        "confirm-final-front-subwoofer-validation",
        "Финальная проверка фронта и сабвуфера",
        (
            WorkflowAction(
                "confirm-final-front-subwoofer-dsp-state",
                "dsp.current_state_fingerprint",
                "dsp_snapshot",
                "Зафиксируйте текущее подтверждённое состояние всех выходов DSP. Не меняйте задержки, полярность и Phase Rotation во время финальной проверки.",
                current_state.fingerprint(),
            ),
            WorkflowAction(
                "confirm-final-front-subwoofer-validation",
                "front_subwoofer.final_validation",
                "confirmation",
                "Завершите итоговую проверку CDT + передние R6 + сабвуфер: проверьте суммирование, отсутствие провалов в области стыков и устойчивость результата повторным измерением. Тыловые Tonemix пока остаются выключенными. Подтвердите этап только после завершения проверки.",
                "front_subwoofer_final_validation_confirmed",
            ),
        ),
    )


def build_final_rear_fill_routing_stage(
    current_state: A10DDSPState,
    *,
    workflow: GuidedWorkflow,
) -> WorkflowStage:
    """Create the rear-pair measurement route only after front/sub validation."""
    if not isinstance(current_state, A10DDSPState):
        raise TypeError("current_state must be an A10DDSPState")
    if not isinstance(workflow, GuidedWorkflow):
        raise TypeError("workflow must be a GuidedWorkflow")
    current_state.require_confirmed_complete()
    workflow.require_stage_confirmation("confirm-final-front-subwoofer-validation")
    snapshot = workflow.confirmed_snapshot.as_dict()
    if snapshot.get("dsp.current_state_fingerprint") != current_state.fingerprint():
        raise RuntimeError(
            "rear-fill measurement requires the latest confirmed DSP state after final front/subwoofer validation"
        )
    return build_group_routing_stage("rear_midbass_stereo")


def build_final_rear_fill_stage(
    current_state: A10DDSPState,
    *,
    workflow: GuidedWorkflow,
    policy: RearFillPolicy = DEFAULT_REAR_FILL_POLICY,
) -> WorkflowStage:
    """Build rear fill only after the final front/subwoofer validation is confirmed."""
    if not isinstance(current_state, A10DDSPState):
        raise TypeError("current_state must be an A10DDSPState")
    if not isinstance(workflow, GuidedWorkflow):
        raise TypeError("workflow must be a GuidedWorkflow")
    current_state.require_confirmed_complete()
    workflow.require_stage_confirmation("confirm-final-front-subwoofer-validation")
    snapshot = workflow.confirmed_snapshot.as_dict()
    if snapshot.get("dsp.current_state_fingerprint") != current_state.fingerprint():
        raise RuntimeError(
            "rear fill requires the latest confirmed DSP state after final front/subwoofer validation"
        )
    guidance = build_rear_fill_guidance_stage(policy)
    return WorkflowStage(
        "optional-rear-fill-after-global-alignment",
        guidance.title,
        guidance.actions,
    )


def build_rear_fill_guidance_stage(
    policy: RearFillPolicy = DEFAULT_REAR_FILL_POLICY,
) -> WorkflowStage:
    """Build a rear-fill guidance stage without inventing a delay target.

    Rear delay is left unset until its acoustic arrival and the front-stage
    listening result have been measured. Any eventual setting must remain
    inside the A10D absolute 0..15 ms range.
    """
    if not isinstance(policy, RearFillPolicy):
        raise TypeError("policy must be a RearFillPolicy")
    actions = []
    for output in (5, 6):
        actions.extend((
            WorkflowAction(
                f"rear-fill-output-{output}-front-alignment-mute",
                f"dsp.output_{output}.enabled_during_front_alignment",
                "rear_fill",
                f"На всех этапах настройки фронтальной сцены оставьте тыловой Tonemix на выходе {output} выключенным. Включайте его только после завершения сведения фронта и сабвуфера.",
                False,
            ),
            WorkflowAction(
                f"rear-fill-output-{output}-relative-level",
                f"rear_fill.output_{output}.target_relative_spl_db",
                "rear_fill",
                f"Настройте акустический уровень выхода {output} примерно на -{policy.initial_attenuation_db:g} дБ относительно фронта; рабочий диапазон -{policy.minimum_attenuation_db:g}…-{policy.maximum_attenuation_db:g} дБ. Это целевой уровень по измерению, а не значение Gain DSP.",
                -policy.initial_attenuation_db,
            ),
            WorkflowAction(
                f"rear-fill-output-{output}-bandwidth",
                f"rear_fill.output_{output}.high_frequency_assessment",
                "rear_fill_diagnostic",
                "Оцените высокочастотный вклад тыла измерением и на слух. Не назначайте LPF, shelving или PEQ автоматически; корректируйте спектр только если тыл перетягивает сцену назад.",
                "measure_before_any_high_frequency_reduction",
            ),
            WorkflowAction(
                f"rear-fill-output-{output}-delay-assessment",
                f"rear_fill.output_{output}.delay_assessment",
                "rear_fill_diagnostic",
                f"Задержка выхода {output} не задаётся заранее. Сначала измерьте акустический приход тылового канала относительно подтверждённого фронтального базиса, затем проверьте влияние на сцену с водительского места. Итоговая задержка должна быть абсолютной, неотрицательной и не превышать 15 мс.",
                "measurement_and_listening_required",
            ),
        ))
    actions.extend((
        WorkflowAction(
            "rear-fill-driver-seat-validation",
            "rear_fill.driver_seat_validation",
            "verification",
            "Сравните фронт с выключенным тылом и с включённым тылом на одинаковой громкости. Тыл должен лишь добавлять ощущение пространства, оставаться едва заметным и не локализоваться за головой. Если сцена смещается назад или теряет фокус — уменьшите уровень и/или дополнительную задержку; если это не помогает, отключите тыл.",
            "barely_audible_ambient_rear_fill_without_rear_localization",
        ),
        WorkflowAction(
            "rear-fill-front-optimizer-exclusion",
            "optimizer.rear_emitters.front_stage_weight",
            "optimizer_policy",
            "Выходы 5 и 6 не участвуют в оптимизации фронтальной сцены. Rear fill настраивается только после завершения фронта и сабвуфера.",
            0.0,
        ),
    ))
    return WorkflowStage(
        "optional-rear-fill-after-front-alignment",
        "Финальная настройка тылового rear fill",
        tuple(actions),
    )


def build_physical_delay_adjustment_stage(
    solution: PhysicalDelaySolution,
    current_state: A10DDSPState,
) -> WorkflowStage:
    """Create absolute DSP delay instructions from repeated microphone arrival measurements.

    This stage covers all seven physical emitters, including the linked
    subwoofer outputs 7+8. It deliberately does not use phase-optimizer delay
    candidates: the absolute targets come from repeated shared-timeline microphone arrivals.
    Speaker distances and manual geometry measurements are not required.
    """
    if not isinstance(solution, PhysicalDelaySolution):
        raise TypeError("solution must be a PhysicalDelaySolution")
    if not isinstance(current_state, A10DDSPState):
        raise TypeError("current_state must be an A10DDSPState")
    current_state.require_confirmed_complete()
    if (not isinstance(solution.source_dsp_state_fingerprint, str)
            or solution.source_dsp_state_fingerprint != current_state.fingerprint()):
        raise RuntimeError(
            "physical delay measurements were not captured with the currently confirmed DSP state"
        )
    if solution.participating_emitter_indices != tuple(range(7)):
        raise ValueError("physical delay stage requires all seven emitters")
    if solution.reference_emitter_index != A10D_REFERENCE_EMITTER_INDEX:
        raise ValueError("physical delay stage must use right CDT output 2 as timing reference")
    if len(solution.target_delays_ms) != 7:
        raise ValueError("physical delay solution must contain seven absolute targets")
    if solution.method != "microphone_arrival_median_with_repeatability_bound":
        raise ValueError("physical delay stage requires microphone-arrival evidence, not geometry estimates")
    if type(solution.measurement_count) is not int or solution.measurement_count < 3:
        raise ValueError("physical delay stage requires at least three repeated captures per emitter")
    if (len(solution.arrival_uncertainty_ms) != 7
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value < 0
                   for value in solution.arrival_uncertainty_ms)):
        raise ValueError("physical delay stage requires finite repeatability bounds for all seven emitters")

    baseline = current_state.as_emitter_dict()
    actions = []
    for index, target in enumerate(solution.target_delays_ms):
        if (isinstance(target, bool) or not isinstance(target, (int, float))
                or not math.isfinite(target) or not 0.0 <= target <= 15.0):
            raise ValueError(f"physical target delay for emitter {index} must be within A10D 0..15 ms")
        channels = A10D_EMITTER_CHANNEL_GROUPS[index]
        previous = baseline[index].delay_ms
        unchanged = math.isclose(float(target), float(previous), rel_tol=0.0, abs_tol=1e-9)
        for channel in channels:
            instruction = (
                f"Оставьте задержку выхода DSP {channel} без изменения: "
                f"{float(target):.3f} мс."
                if unchanged else
                f"Установите абсолютную задержку выхода DSP {channel}: {float(target):.3f} мс."
            )
            actions.append(WorkflowAction(
                f"physical-delay-output-{channel}",
                f"dsp.output_{channel}.delay_ms",
                "dsp",
                instruction + " Значение рассчитано по повторным акустическим измерениям микрофона; ручные расстояния не требуются. Полярность, Phase Rotation, кроссоверы и PEQ на этом этапе не меняйте.",
                float(target),
            ))
    actions.append(WorkflowAction(
        "physical-delay-microphone-evidence",
        "alignment.physical_delay_measurements",
        "verification",
        f"Подтвердите исходные повторные измерения всех семи излучателей: по {solution.measurement_count} принятым захватам на каждый. Правый CDT (выход 2) использовался как общий акустический временной маркер; разброс прихода проверен, ручные расстояния и геометрические оценки не применялись.",
        "all_seven_emitters_microphone_arrivals_confirmed",
    ))
    return WorkflowStage(
        "apply-physical-arrival-delays",
        "Физическая временная привязка всех семи излучателей",
        tuple(actions),
    )


def build_front_alignment_followup_stages(
    recommendations,
    current_state: A10DDSPState,
    *, workflow: GuidedWorkflow,
    include_rear_fill: bool = False,
    rear_fill_policy: RearFillPolicy = DEFAULT_REAR_FILL_POLICY,
) -> tuple[WorkflowStage, ...]:
    """Build the ordered post-optimization stages for a front-stage SQ system.

    This factory applies front-stage DSP recommendations only. Rear fill is
    deliberately a separate terminal stage and cannot be appended here: the
    final front/subwoofer validation must happen first.
    """
    if not isinstance(include_rear_fill, bool):
        raise TypeError("include_rear_fill must be boolean")
    if include_rear_fill:
        raise ValueError(
            "rear fill must be added only after final front/subwoofer validation"
        )
    if getattr(recommendations, "alignment_scope", None) != "front_stage":
        raise ValueError("front alignment follow-up requires front_stage optimizer scope")
    return (build_dsp_adjustment_stage(recommendations, current_state, workflow=workflow),)




def append_physical_delay_adjustment_stage(
    workflow: GuidedWorkflow,
    sessions,
    current_state: A10DDSPState,
    current_delay_ms,
    *,
    max_relative_uncertainty_ms: float,
) -> PhysicalDelaySolution:
    """Derive and append the physical-delay stage after the initial capture plan.

    The seven sessions must have been captured with the exact currently
    confirmed DSP fingerprint. This only adds a measured proposal; it never
    changes DSP state or acknowledges user actions.
    """
    if not isinstance(workflow, GuidedWorkflow):
        raise TypeError("workflow must be a GuidedWorkflow")
    if not workflow.is_complete:
        raise RuntimeError("initial measurement workflow must be complete before physical-delay planning")
    if not isinstance(current_state, A10DDSPState):
        raise TypeError("current_state must be an A10DDSPState")
    current_state.require_confirmed_complete()
    solution = derive_acoustic_delay_targets_from_sessions(
        sessions, current_delay_ms,
        max_relative_uncertainty_ms=max_relative_uncertainty_ms,
    )
    if solution.source_dsp_state_fingerprint != current_state.fingerprint():
        raise RuntimeError("physical-delay sessions do not match the currently confirmed DSP state")
    workflow.append_stages((build_physical_delay_adjustment_stage(solution, current_state),))
    return solution


def build_post_physical_delay_measurement_stage(
    current_state: A10DDSPState,
    *,
    workflow: GuidedWorkflow,
    sessions,
) -> WorkflowStage:
    """Gate phase work on fresh seven-emitter sessions after delay application."""
    if not isinstance(current_state, A10DDSPState):
        raise TypeError("current_state must be an A10DDSPState")
    current_state.require_confirmed_complete()
    if not isinstance(workflow, GuidedWorkflow):
        raise TypeError("workflow must be a GuidedWorkflow")
    workflow.require_stage_confirmation(_PHYSICAL_DELAY_STAGE_ID)
    snapshot = workflow.confirmed_snapshot.as_dict()
    for key, value in current_state.to_snapshot_values().items():
        if not key.endswith(".delay_ms"):
            continue
        saved = snapshot.get(key)
        if (isinstance(saved, bool) or not isinstance(saved, (int, float))
                or not math.isfinite(saved)
                or not math.isclose(float(saved), float(value), rel_tol=0.0, abs_tol=1e-9)):
            raise RuntimeError("newly confirmed DSP snapshot does not match the applied physical-delay settings")
    session_items = tuple(sessions)
    expected_groups = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
    if len(session_items) != 7:
        raise ValueError("post-delay phase baseline requires seven fresh emitter sessions")
    fingerprint = current_state.fingerprint()
    common_system_context = None
    common_summation_context_fingerprint = None
    for index, (session, group) in enumerate(zip(session_items, expected_groups)):
        if getattr(session, "channel_group", None) != group:
            raise ValueError(f"post-delay session {index} must represent output group {group}")

        context = getattr(session, "summation_context", None)
        if getattr(context, "dsp_state_fingerprint", None) != fingerprint:
            raise RuntimeError("pre-delay or stale-DSP measurement sessions cannot be used for phase optimization")
        system_context = getattr(session, "system_context_fingerprint", None)
        context_system = getattr(context, "system_context_fingerprint", None)
        if (not isinstance(system_context, str) or not system_context.strip()
                or context_system != system_context):
            raise RuntimeError("post-delay sessions must carry one matching confirmed system context")
        if common_system_context is None:
            common_system_context = system_context
        elif system_context != common_system_context:
            raise RuntimeError("post-delay emitter sessions were captured under different system contexts")

        context_fingerprint = getattr(context, "fingerprint", None)
        if not callable(context_fingerprint):
            raise TypeError("post-delay session summation context must provide a stable fingerprint")
        context_digest = context_fingerprint()
        if common_summation_context_fingerprint is None:
            common_summation_context_fingerprint = context_digest
        elif context_digest != common_summation_context_fingerprint:
            raise RuntimeError("post-delay emitter sessions do not share identical summation measurement conditions")

        repeatability = getattr(session, "repeatability_result", None)
        report = getattr(repeatability, "report", None)
        responses = tuple(getattr(session, "responses", ()))
        completed_repeats = getattr(session, "completed_repeats", None)
        measurement_count = getattr(report, "measurement_count", None)
        if (getattr(repeatability, "accepted", False) is not True
                or getattr(report, "accepted", False) is not True):
            raise RuntimeError(f"post-delay emitter session {index} has not passed FRF repeatability")
        if (type(measurement_count) is not int or measurement_count < 3
                or type(completed_repeats) is not int
                or completed_repeats != measurement_count
                or len(responses) != measurement_count):
            raise ValueError(f"post-delay emitter session {index} must contain at least three accepted, repeatability-checked captures")

        # Multi-level linearity is not a prerequisite for phase-only alignment.
        # It is checked at the later summation-validation gate, where level
        # dependence can actually invalidate the combined response.
    return WorkflowStage(
        "verify-post-physical-delay-measurements",
        "Повторные измерения после физической временной привязки",
        (
            WorkflowAction(
                "confirm-post-physical-delay-dsp-snapshot",
                "alignment.post_physical_delay_dsp_fingerprint",
                "dsp_snapshot",
                "Подтвердите, что новые измерения выполнены после ввода всех абсолютных задержек A10D и с неизменными полярностью, Phase Rotation, кроссоверами и PEQ.",
                fingerprint,
            ),
            WorkflowAction(
                "confirm-post-physical-delay-captures",
                "alignment.post_physical_delay_measurements",
                "verification",
                "Подтвердите, что получены новые принятые измерительные сессии для всех семи излучателей с текущим DSP-состоянием. Старые FRF, снятые до изменения задержек, для фазовой оптимизации не использовать.",
                "seven_fresh_post_delay_sessions_confirmed",
            ),
        ),
    )



def build_rew_dsp_adjustment_stage(recommendations, current_state: A10DDSPState) -> WorkflowStage:
    """Build practical manual DSP instructions from absolute REW recommendations.

    The REW adapter has already composed phase controls with the confirmed
    baseline. delay_ms, phase_rotation_deg and polarity_inverted are final
    absolute targets, not corrections to add a second time.
    """
    if not isinstance(current_state, A10DDSPState):
        raise TypeError("current_state must be an A10DDSPState")
    current_state.require_confirmed_complete()
    fingerprint = getattr(recommendations, "source_dsp_state_fingerprint", None)
    if not isinstance(fingerprint, str) or fingerprint != current_state.fingerprint():
        raise RuntimeError("REW recommendations do not match the currently confirmed A10D DSP baseline")
    context_fingerprint = getattr(recommendations, "source_measurement_context_fingerprint", None)
    if not isinstance(context_fingerprint, str) or not context_fingerprint.strip():
        raise ValueError("REW recommendations must retain their measurement-context fingerprint")
    emitters = getattr(recommendations, "emitters", None)
    if not isinstance(emitters, tuple) or len(emitters) != 7:
        raise ValueError("REW recommendations must contain seven ordered physical emitters")
    scope = getattr(recommendations, "alignment_scope", None)
    included_by_scope = {
        "front_midbass": (0, 1, 2, 3),
        "front_stage": (0, 1, 2, 3, 6),
        "all_emitters": (0, 1, 2, 3, 4, 5, 6),
    }
    if scope not in included_by_scope:
        raise ValueError("unsupported REW alignment scope")
    included = included_by_scope[scope]
    current = current_state.as_emitter_dict()
    common_offset = getattr(recommendations, "common_delay_offset_ms", None)
    if (isinstance(common_offset, bool) or not isinstance(common_offset, (int, float))
            or not math.isfinite(common_offset)):
        raise ValueError("REW recommendations must contain a finite common delay offset")

    parsed = {}
    for index, result in enumerate(emitters):
        if tuple(getattr(result, "channel_group", ())) != A10D_EMITTER_CHANNEL_GROUPS[index]:
            raise ValueError("REW recommendation order does not match A10D physical outputs")
        if bool(getattr(result, "is_reference", False)) != (index == A10D_REFERENCE_EMITTER_INDEX):
            raise ValueError("only CH2 right CDT ES-02A may be designated as the REW timing-reference identity")
        optimized = getattr(result, "optimized", False)
        if not isinstance(optimized, bool):
            raise ValueError(f"invalid optimized flag for physical emitter {index}")
        delay = getattr(result, "delay_ms", None)
        relative_delay = getattr(result, "relative_delay_ms", None)
        rotation = getattr(result, "phase_rotation_deg", None)
        polarity = getattr(result, "polarity_inverted", None)
        if (isinstance(relative_delay, bool) or not isinstance(relative_delay, (int, float))
                or not math.isfinite(relative_delay)):
            raise ValueError(f"invalid relative delay correction for emitter {index}")
        if (isinstance(delay, bool) or not isinstance(delay, (int, float))
                or not math.isfinite(delay) or not 0.0 <= delay <= 15.0):
            raise ValueError(f"invalid absolute A10D delay recommendation for emitter {index}")
        if (type(rotation) is not int or not 0 <= rotation <= 360 or rotation % 6):
            raise ValueError(f"invalid A10D Phase Rotation recommendation for emitter {index}")
        if not isinstance(polarity, bool):
            raise ValueError(f"invalid absolute polarity recommendation for emitter {index}")
        offset = float(common_offset) if index in included else 0.0
        expected_delay = current[index].delay_ms + float(relative_delay) + offset
        if not math.isclose(float(delay), expected_delay, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError(f"absolute delay for emitter {index} is inconsistent with its DSP baseline and correction")
        desired_polarity = 180 if polarity else 0
        if index not in included:
            if (optimized or not math.isclose(float(relative_delay), 0.0, rel_tol=0.0, abs_tol=1e-10)
                    or not math.isclose(float(delay), current[index].delay_ms, rel_tol=0.0, abs_tol=1e-8)
                    or rotation != current[index].phase_rotation_deg
                    or desired_polarity != current[index].polarity_deg):
                raise ValueError(f"emitter {index} is excluded from {scope} and must remain unchanged")
        elif not optimized:
            # An emitter without usable overlap data may still receive the
            # same common delay offset as every included emitter: this does
            # not alter its relative timing. It must not receive an
            # emitter-specific delay, polarity, or phase recommendation.
            if (not math.isclose(float(relative_delay), 0.0, rel_tol=0.0, abs_tol=1e-10)
                    or rotation != current[index].phase_rotation_deg
                    or desired_polarity != current[index].polarity_deg):
                raise ValueError(
                    f"unoptimized emitter {index} may receive only the common delay offset; "
                    "its relative delay, polarity, and Phase Rotation must remain unchanged"
                )
        parsed[index] = (float(delay), rotation, desired_polarity)

    if scope == "front_stage":
        delay_shifts = [parsed[i][0] - current[i].delay_ms for i in (0, 1, 2, 3)]
        if max(delay_shifts) - min(delay_shifts) > 1e-8:
            raise ValueError("front-stage recommendations must move CH1–CH4 by one common delay change")
        phase_shifts = [
            (parsed[i][1] + parsed[i][2]
             - current[i].phase_rotation_deg - current[i].polarity_deg) % 360
            for i in (0, 1, 2, 3)
        ]
        if len(set(phase_shifts)) != 1:
            raise ValueError("front-stage recommendations must apply one common phase change to CH1–CH4")

    actions = []
    unchanged_lines = []
    field_names = {
        "delay": ("delay_ms", "Delay", "ms"),
        "polarity": ("polarity_deg", "Polarity", "°"),
        "phase-rotation": ("phase_rotation_deg", "Phase Rotation", "°"),
    }
    for index in included:
        delay, rotation, polarity = parsed[index]
        baseline = current[index]
        for channel in A10D_EMITTER_CHANNEL_GROUPS[index]:
            values = (
                ("delay", delay, baseline.delay_ms),
                ("polarity", polarity, baseline.polarity_deg),
                ("phase-rotation", rotation, baseline.phase_rotation_deg),
            )
            for field, desired, previous in values:
                field_key, label, unit = field_names[field]
                if math.isclose(float(desired), float(previous), rel_tol=0.0, abs_tol=1e-8):
                    unchanged_lines.append(
                        f"CH{channel} {label}: оставить {previous:g} {unit}"
                    )
                    continue
                actions.append(WorkflowAction(
                    f"rew-dsp-output-{channel}-{field}",
                    f"dsp.output_{channel}.{field_key}",
                    "dsp_recommendation",
                    f"Установите {label} {desired:g} {unit} на выходе DSP {channel}. Текущее значение: {previous:g} {unit}.",
                    desired,
                ))

    excluded_descriptions = {
        "front_midbass": "CH5–CH6 (тыловые Tonemix) и CH7+CH8 (сабвуфер)",
        "front_stage": "CH5–CH6 (тыловые Tonemix)",
        "all_emitters": "",
    }
    if excluded_descriptions[scope]:
        unchanged_lines.append(f"{excluded_descriptions[scope]}: настройки не менять на этом этапе")
    if unchanged_lines:
        actions.append(WorkflowAction(
            "rew-dsp-unchanged-summary",
            "dsp.unchanged_settings_summary",
            "dsp_summary",
            "Без изменений:\n" + "\n".join(unchanged_lines),
            "unchanged_settings_reviewed",
        ))
    if not actions:
        actions.append(WorkflowAction(
            "rew-dsp-no-change", "dsp.recommendation_review", "verification",
            "На этом этапе изменения DSP не требуются. Оставьте текущие значения и выполните контрольное измерение.",
            "no_change",
        ))
    actions.append(WorkflowAction(
        "rew-delay-resolution-warning",
        "dsp.delay_resolution_acknowledgement",
        "warning",
        "Шаг регулировки Delay на Awave A10D пока не подтверждён. Перед вводом убедитесь, что DSP принимает рекомендованную точность. Не округляйте значение автоматически; если такую точность установить нельзя, уточните допустимый шаг и пересчитайте рекомендации.",
        "delay_resolution_reviewed",
    ))
    if not bool(getattr(recommendations, "phase_model_verified", False)):
        actions.append(WorkflowAction(
            "rew-phase-model-warning", "dsp.phase_model_acknowledgement", "warning",
            "Модель Phase Rotation пока не подтверждена измерениями на реальном Awave A10D. Проверьте результат повторным измерением после ручного ввода.",
            "provisional_phase_rotation_model_reviewed",
        ))
    if not bool(getattr(recommendations, "converged", True)):
        actions.append(WorkflowAction(
            "rew-optimizer-convergence-warning", "dsp.optimizer_convergence_acknowledgement", "warning",
            "Оптимизатор не подтвердил сходимость. Значения предварительные; проверьте результат повторными измерениями REW.",
            "non_converged_recommendation_reviewed",
        ))
    title = {
        "front_midbass": "Ручные настройки DSP: CDT + передние R6",
        "front_stage": "Ручные настройки DSP: передняя сцена + сабвуфер",
        "all_emitters": "Ручные настройки DSP: все излучатели",
    }[scope]
    return WorkflowStage(
        "apply-rew-alignment-recommendations", title, tuple(actions),
        auto_confirm_if_unchanged=False,
    )
