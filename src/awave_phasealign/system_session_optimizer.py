"""Build phase-alignment input from accepted REW-baselined sessions with locked physical delays.

Every emitter must declare its acoustic crossover baseline. Measured FRFs,
not nominal filter labels, remain authoritative for actual spectral overlap.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields, replace

import numpy as np

from .acoustic_crossover import (
    AcousticCrossoverConfig, acoustic_crossover_system_fingerprint,
    diagnose_acoustic_crossover_trends,
)
from .global_optimizer import (
    A10D_EMITTER_CHANNEL_GROUPS, SystemAlignmentResult, optimize_system_alignment,
)
from .a10d_dsp_state import A10DDSPState
from .rigid_group_delay import (
    RigidGroupDelayResult, optimize_front_subwoofer_rigid_delay,
)
from .rear_pair_delay import RearPairDelayResult, optimize_rear_pair_delay
from .session import MeasurementSession
from .summation_context import frequency_grid_fingerprint
from .workflow import MeasurementState


def optimize_measured_system(
    sessions: Sequence[MeasurementSession],
    *,
    delay_candidates_ms: np.ndarray,
    allow_polarity_inversion: bool = True,
    max_iterations: int = 20,
    alignment_scope: str = "front_stage",
    current_dsp_state: A10DDSPState | None = None,
) -> SystemAlignmentResult | RigidGroupDelayResult | RearPairDelayResult:
    """Optimize measured A10D emitters in physical order (front-stage by default).

    sessions order: outputs 1, 2 (fixed right-CDT reference), 3, 4, 5, 6,
    then the linked subwoofer group 7-8. Each session must have completed its
    required repeat series and passed actual repeatability assessment, which
    places it in RECOMMENDATION state.

    `alignment_scope="front_stage"` is the default: rear Tonemix channels 5/6 are
    excluded from the phase objective and returned as unoptimized. Use
    `alignment_scope="all_emitters"` only for a separately intended all-source task.
    `alignment_scope="rear_pair_isolated"` evaluates the Tonemix L/R sum independently;
    `alignment_scope="front_subwoofer_rigid"` evaluates the bass sum (R6 L/R + sub)
    while preserving the rigid front-block grouping. These diagnostic scopes require
    a matching confirmed DSP baseline. In every scope, the actual workflow passes
    a zero-only delay grid after physical delays have been confirmed. The public
    `delay_candidates_ms` argument is retained for compatibility but is not used
    to recommend further time shifts.

    Physical time alignment is performed first by the separate all-emitter geometry stage.
    This optimizer then adjusts only polarity and discrete Phase Rotation. Delay
    correction is locked until a measured uncertainty bound and repeat confirmation exist.

    REW remains responsible for the acoustic response, crossover and EQ baseline;
    this function never alters them. Every session must explicitly declare HPF
    and LPF metadata, using None for OFF. The declared configuration is hashed
    into the result so later code can detect a stale recommendation.

    Usable bins are the intersection of valid bins across accepted repeats.
    Nominal frequencies do not create hard masks or weights. A conservative
    directional trend screen compares measured median levels on broad flanks
    around each declared filter. It reports supporting/opposing/inconclusive
    trends, but does not estimate filter order or slope and does not change the
    phase objective. Measured complex FRFs remain authoritative.
    """
    if not isinstance(sessions, Sequence) or isinstance(sessions, (str, bytes)):
        raise TypeError("sessions must be a sequence of seven MeasurementSession objects")
    if len(sessions) != 7:
        raise ValueError("exactly seven sessions are required in A10D physical output order")
    if alignment_scope not in {"front_stage", "all_emitters", "front_subwoofer_rigid", "rear_pair_isolated"}:
        raise ValueError("alignment_scope must be front_stage, all_emitters, front_subwoofer_rigid or rear_pair_isolated")
    if alignment_scope in {"front_subwoofer_rigid", "rear_pair_isolated"}:
        if not isinstance(current_dsp_state, A10DDSPState):
            raise TypeError(f"{alignment_scope} scope requires the confirmed current_dsp_state")
        current_dsp_state.require_confirmed_complete()
    elif current_dsp_state is not None:
        raise ValueError("current_dsp_state is accepted only for baseline-bound scopes")
    if any(not isinstance(session, MeasurementSession) for session in sessions):
        raise TypeError("every item in sessions must be a MeasurementSession")
    if len({id(session) for session in sessions}) != 7:
        raise ValueError("each physical emitter must have its own distinct measurement session")
    capture_contexts = {session.context_fingerprint for session in sessions}
    if len(capture_contexts) != 7:
        raise ValueError(
            "each emitter session must have its own distinct capture context fingerprint"
        )
    full_contexts = tuple(session.summation_context for session in sessions)
    if any(context is None for context in full_contexts):
        raise ValueError(
            "all seven sessions must carry a complete SummationMeasurementContext; "
            "system_context_fingerprint alone is not sufficient"
        )
    first_context = full_contexts[0]
    if (alignment_scope in {"front_subwoofer_rigid", "rear_pair_isolated"}
            and first_context.dsp_state_fingerprint != current_dsp_state.fingerprint()):
        raise ValueError(
            "confirmed current DSP baseline does not match the DSP state used for these measurements"
        )
    if any(
        session.system_context_fingerprint is not None
        and session.system_context_fingerprint != first_context.system_context_fingerprint
        for session in sessions
    ):
        raise ValueError("legacy system_context_fingerprint conflicts with full summation measurement context")
    if any(context.fingerprint() != first_context.fingerprint() for context in full_contexts[1:]):
        differing = next(
            field.name
            for field in fields(first_context)
            if any(getattr(context, field.name) != getattr(first_context, field.name)
                   for context in full_contexts[1:])
        )
        raise ValueError(
            f"all seven sessions must share identical summation measurement context; {differing} differs"
        )
    actual_groups = tuple(session.channel_group for session in sessions)
    if actual_groups != A10D_EMITTER_CHANNEL_GROUPS:
        raise ValueError(
            "sessions must be bound to A10D output groups in exact order: "
            "(1,), (2,), (3,), (4,), (5,), (6,), (7, 8)"
        )
    for index, session in enumerate(sessions):
        if session.state is not MeasurementState.RECOMMENDATION:
            raise RuntimeError(
                f"session {index} ({session.speaker_id}) has not passed repeatability "
                "and reached the recommendation state"
            )
        if alignment_scope in {"front_subwoofer_rigid", "rear_pair_isolated"}:
            linearity = session.linearity_validation
            if linearity is None or not linearity.accepted or linearity.status != "accepted":
                raise RuntimeError(
                    f"session {index} ({session.speaker_id}) has not passed multi-level linearity validation"
                )
            if linearity.context_fingerprint != session.context_fingerprint:
                raise ValueError(f"session {index} has stale multi-level linearity context")
            if linearity.reference_path_fingerprint != first_context.reference_path_fingerprint:
                raise ValueError(f"session {index} has stale multi-level linearity reference path")
            if (len(linearity.low_level_captures) < 2
                    or len(linearity.high_level_captures) < 2):
                raise ValueError(f"session {index} linearity evidence has insufficient captured repeats")
            for captures, expected_level in (
                (linearity.low_level_captures, linearity.low_level_dbfs),
                (linearity.high_level_captures, linearity.high_level_dbfs),
            ):
                for capture in captures:
                    if (capture.context_fingerprint != session.context_fingerprint
                            or capture.reference_path_fingerprint != first_context.reference_path_fingerprint
                            or not np.isclose(capture.playback_level_dbfs, expected_level, rtol=0.0, atol=1e-6)):
                        raise ValueError(f"session {index} has stale or inconsistent captured linearity evidence")
            if not linearity.threshold_basis.strip() or not linearity.threshold_basis_fingerprint.strip():
                raise ValueError(f"session {index} has no traceable linearity threshold basis")
        if session.completed_repeats < 2 or len(session.responses) != session.completed_repeats:
            raise RuntimeError(f"session {index} does not contain a complete accepted repeat series")
        if not session.speaker_id.strip():
            raise ValueError(f"session {index} has an empty emitter identifier")

    missing_crossover = [index for index, session in enumerate(sessions)
                         if not isinstance(session.acoustic_crossover, AcousticCrossoverConfig)]
    if missing_crossover:
        raise ValueError(
            "every emitter must declare acoustic HPF/LPF metadata (use None explicitly for OFF); " +
            f"missing session indices: {missing_crossover}"
        )

    first_grid = np.asarray(sessions[0].responses[0].frequencies_hz, dtype=np.float64)
    if (first_grid.ndim != 1 or len(first_grid) < 3
            or not np.all(np.isfinite(first_grid))
            or np.any(first_grid <= 0.0)
            or np.any(np.diff(first_grid) <= 0.0)):
        raise ValueError(
            "measurement frequency grid must contain at least three finite, positive, strictly increasing bins"
        )
    if frequency_grid_fingerprint(first_grid) != first_context.frequency_grid_fingerprint:
        raise ValueError("session frequency grid does not match shared summation context")
    for index, session in enumerate(sessions):
        for repeat_index, response in enumerate(session.responses):
            grid = np.asarray(response.frequencies_hz, dtype=np.float64)
            if (grid.shape != first_grid.shape
                    or not np.all(np.isfinite(grid))
                    or not np.allclose(grid, first_grid, rtol=0.0, atol=1e-9)):
                raise ValueError(
                    f"session {index} repeat {repeat_index} uses an incompatible frequency grid"
                )
            transfer = np.asarray(response.transfer)
            valid_bins = np.asarray(response.valid_bins)
            if transfer.shape != first_grid.shape:
                raise ValueError(
                    f"session {index} repeat {repeat_index} has an invalid transfer array shape"
                )
            if valid_bins.shape != first_grid.shape or valid_bins.dtype != np.dtype(bool):
                raise ValueError(
                    f"session {index} repeat {repeat_index} has an invalid valid_bins array"
                )

    responses = np.zeros((7, len(first_grid)), dtype=np.complex128)
    usable_masks = np.zeros((7, len(first_grid)), dtype=np.bool_)
    phase_repeatability_weights = np.zeros((7, len(first_grid)), dtype=np.float64)
    for index, session in enumerate(sessions):
        repeats = session.responses
        common_valid = np.logical_and.reduce([
            np.asarray(response.valid_bins, dtype=np.bool_) for response in repeats
        ])
        if common_valid.shape != first_grid.shape:
            raise ValueError(f"session {index} contains an invalid valid_bins shape")
        repeatability = session.repeatability_result
        if (repeatability is None or not repeatability.accepted
                or repeatability.report is None):
            raise RuntimeError(
                f"session {index} has no accepted repeatability mask for its current series"
            )
        repeatability_grid = np.asarray(
            repeatability.report.frequencies_hz, dtype=np.float64,
        )
        repeatability_mask = np.asarray(
            repeatability.report.valid_bins,
        )
        if (repeatability_grid.shape != first_grid.shape
                or not np.all(np.isfinite(repeatability_grid))
                or not np.allclose(repeatability_grid, first_grid, rtol=0.0, atol=1e-9)):
            raise ValueError(
                f"session {index} repeatability report uses an incompatible frequency grid"
            )
        if (repeatability_mask.shape != first_grid.shape
                or repeatability_mask.dtype != np.dtype(bool)):
            raise ValueError(
                f"session {index} repeatability report has an invalid valid_bins mask"
            )
        phase_consistency = np.asarray(
            repeatability.report.phase_consistency, dtype=np.float64,
        )
        if phase_consistency.shape != first_grid.shape:
            raise ValueError(
                f"session {index} repeatability report has an invalid phase_consistency shape"
            )
        selected = common_valid & repeatability_mask
        selected_consistency = phase_consistency[selected]
        if (not np.all(np.isfinite(selected_consistency))
                or np.any((selected_consistency < 0) | (selected_consistency > 1))):
            raise ValueError(
                f"session {index} repeatability report has invalid phase consistency values"
            )
        phase_repeatability_weights[index, selected] = selected_consistency
        if not np.any(selected):
            raise ValueError(
                f"session {index} has no frequency bins jointly valid across repeats"
            )
        stacked = np.stack([
            np.asarray(response.transfer, dtype=np.complex128) for response in repeats
        ])
        if not np.all(np.isfinite(stacked[:, selected])):
            raise ValueError(f"session {index} contains non-finite transfer values in jointly valid bins")
        selected_transfers = stacked[:, selected]
        # Scale real and imaginary components before averaging. A direct
        # complex mean can overflow its intermediate sum even when the
        # mathematical mean of finite inputs is itself representable.
        component_scale = max(
            float(np.max(np.abs(selected_transfers.real))),
            float(np.max(np.abs(selected_transfers.imag))),
        )
        if component_scale > 0.0:
            mean_transfer = (
                np.mean(selected_transfers / component_scale, axis=0)
                * component_scale
            )
        else:
            mean_transfer = np.zeros(selected_transfers.shape[1], dtype=np.complex128)
        responses[index, selected] = mean_transfer
        usable_masks[index] = selected

    configs = tuple(session.acoustic_crossover for session in sessions)
    magnitude_db = 20.0 * np.log10(np.maximum(
        np.abs(responses), np.finfo(np.float64).tiny,
    ))
    crossover_diagnostics = diagnose_acoustic_crossover_trends(
        first_grid, magnitude_db, usable_masks, configs,
    )
    crossover_fingerprint = acoustic_crossover_system_fingerprint(configs)
    if alignment_scope == "rear_pair_isolated":
        current_emitters = current_dsp_state.as_emitter_dict()
        current_delays = np.asarray(
            [current_emitters[index].delay_ms for index in range(7)],
            dtype=np.float64,
        )
        result = optimize_rear_pair_delay(
            first_grid,
            responses,
            active_masks=usable_masks,
            current_delay_ms=current_delays,
            shift_candidates_ms=np.asarray([0.0], dtype=np.float64),
            phase_repeatability=phase_repeatability_weights,
        )
        return replace(
            result,
            acoustic_crossover_fingerprint=crossover_fingerprint,
            crossover_diagnostics=crossover_diagnostics,
            source_dsp_state_fingerprint=current_dsp_state.fingerprint(),
        )
    if alignment_scope == "front_subwoofer_rigid":
        current_emitters = current_dsp_state.as_emitter_dict()
        current_delays = np.asarray(
            [current_emitters[index].delay_ms for index in range(7)],
            dtype=np.float64,
        )
        result = optimize_front_subwoofer_rigid_delay(
            first_grid,
            responses,
            active_masks=usable_masks,
            current_delay_ms=current_delays,
            shift_candidates_ms=np.asarray([0.0], dtype=np.float64),
            phase_repeatability=phase_repeatability_weights,
        )
        return replace(
            result,
            acoustic_crossover_fingerprint=crossover_fingerprint,
            crossover_diagnostics=crossover_diagnostics,
            source_dsp_state_fingerprint=current_dsp_state.fingerprint(),
        )
    result = optimize_system_alignment(
        first_grid,
        responses,
        active_masks=usable_masks,
        delay_candidates_ms=np.asarray([0.0], dtype=np.float64),
        phase_repeatability=phase_repeatability_weights,
        allow_polarity_inversion=allow_polarity_inversion,
        max_iterations=max_iterations,
        alignment_scope=alignment_scope,
    )
    return replace(
        result,
        acoustic_crossover_fingerprint=crossover_fingerprint,
        crossover_diagnostics=crossover_diagnostics,
        source_dsp_state_fingerprint=first_context.dsp_state_fingerprint,
    )
