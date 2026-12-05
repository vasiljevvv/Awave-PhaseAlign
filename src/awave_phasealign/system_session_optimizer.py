"""Build optimizer input only from accepted measurement sessions.

The caller supplies crossover/passband masks explicitly. This module never
infers driver bands from speaker names or measured response magnitude.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .global_optimizer import (
    A10D_EMITTER_CHANNEL_GROUPS, SystemAlignmentResult, optimize_system_alignment,
)
from .session import MeasurementSession
from .workflow import MeasurementState
from .crossover_config import (
    EmitterAcousticCrossover, acoustic_crossover_fingerprint,
    validate_system_acoustic_crossovers,
)


def optimize_measured_system(
    sessions: Sequence[MeasurementSession],
    *,
    active_masks: np.ndarray,
    acoustic_crossovers: Sequence[EmitterAcousticCrossover],
    delay_candidates_ms: np.ndarray,
    allow_polarity_inversion: bool = True,
    max_iterations: int = 20,
) -> SystemAlignmentResult:
    """Optimize seven measured emitters in physical A10D output order.

    sessions order: outputs 1, 2 (fixed right-CDT reference), 3, 4, 5, 6,
    then the linked subwoofer group 7-8. Each session must have completed its
    required repeat series and passed actual repeatability assessment, which
    places it in RECOMMENDATION state.

    acoustic_crossovers is the mandatory user description of actual acoustic
    HPF/LPF boundaries, not the A10D digital filter menu. The exact declaration
    is fingerprinted and must match the fingerprint captured by every session.
    A changed boundary invalidates old sessions. These descriptors do not prove
    acoustic slope or define hard cutoffs: active_masks remain derived separately
    from measured/validated acoustic evidence and are supplied here.

    active_masks is a user/project-derived boolean array [7, frequency_bins]
    describing selected crossover passbands. It is intersected with bins valid
    in every accepted repeat for that emitter. No passband is guessed.

    The representative FRF is the complex arithmetic mean across accepted
    repeats, computed only on bins valid in every repeat. Coherence is not
    fabricated; the downstream optimizer uses its documented uniform weighting.
    """
    if not isinstance(sessions, Sequence) or isinstance(sessions, (str, bytes)):
        raise TypeError("sessions must be a sequence of seven MeasurementSession objects")
    validated_crossovers = validate_system_acoustic_crossovers(acoustic_crossovers)
    expected_acoustic_fingerprint = acoustic_crossover_fingerprint(validated_crossovers)
    if len(sessions) != 7:
        raise ValueError("exactly seven sessions are required in A10D physical output order")
    if any(not isinstance(session, MeasurementSession) for session in sessions):
        raise TypeError("every item in sessions must be a MeasurementSession")
    if len({id(session) for session in sessions}) != 7:
        raise ValueError("each physical emitter must have its own distinct measurement session")
    capture_contexts = {session.context_fingerprint for session in sessions}
    if len(capture_contexts) != 7:
        raise ValueError(
            "each emitter session must have its own distinct capture context fingerprint"
        )
    shared_contexts = {session.system_context_fingerprint for session in sessions}
    if len(shared_contexts) != 1 or None in shared_contexts:
        raise ValueError(
            "all seven sessions must declare the same non-empty system_context_fingerprint"
        )
    actual_groups = tuple(session.channel_group for session in sessions)
    if actual_groups != A10D_EMITTER_CHANNEL_GROUPS:
        raise ValueError(
            "sessions must be bound to A10D output groups in exact order: "
            "(1,), (2,), (3,), (4,), (5,), (6,), (7, 8)"
        )
    if tuple(item.channel_group for item in validated_crossovers) != actual_groups:
        raise ValueError("acoustic crossover records do not match the physical channel groups of the sessions")
    for index, session in enumerate(sessions):
        if session.state is not MeasurementState.RECOMMENDATION:
            raise RuntimeError(
                f"session {index} ({session.speaker_id}) has not passed repeatability "
                "and reached the recommendation state"
            )
        if session.completed_repeats < 2 or len(session.responses) != session.completed_repeats:
            raise RuntimeError(f"session {index} does not contain a complete accepted repeat series")
        if not session.speaker_id.strip():
            raise ValueError(f"session {index} has an empty emitter identifier")

    for index, session in enumerate(sessions):
        if session.acoustic_crossover_fingerprint != expected_acoustic_fingerprint:
            raise ValueError(
                f"session {index} acoustic crossover fingerprint is missing or stale; "
                "remeasure after changing acoustic HPF/LPF"
            )

    first_grid = np.asarray(sessions[0].responses[0].frequencies_hz, dtype=np.float64)
    if first_grid.ndim != 1 or len(first_grid) < 3:
        raise ValueError("measurement sessions must share a frequency grid with at least three bins")
    for index, session in enumerate(sessions[1:], start=1):
        for repeat_index, response in enumerate(session.responses):
            grid = np.asarray(response.frequencies_hz, dtype=np.float64)
            if (grid.shape != first_grid.shape
                    or not np.allclose(grid, first_grid, rtol=0.0, atol=1e-9)):
                raise ValueError(
                    f"session {index} repeat {repeat_index} uses an incompatible frequency grid"
                )

    raw_masks = np.asarray(active_masks)
    if raw_masks.shape != (7, len(first_grid)) or raw_masks.dtype != np.bool_:
        raise ValueError("active_masks must be a boolean array shaped [7, frequency_bins]")

    responses = np.zeros((7, len(first_grid)), dtype=np.complex128)
    usable_masks = np.zeros((7, len(first_grid)), dtype=np.bool_)
    for index, session in enumerate(sessions):
        repeats = session.responses
        common_valid = np.logical_and.reduce([
            np.asarray(response.valid_bins, dtype=np.bool_) for response in repeats
        ])
        selected = raw_masks[index] & common_valid
        if not np.any(selected):
            raise ValueError(
                f"session {index} has no bins jointly valid across repeats inside its selected passband"
            )
        stacked = np.stack([
            np.asarray(response.transfer, dtype=np.complex128) for response in repeats
        ])
        if not np.all(np.isfinite(stacked[:, selected])):
            raise ValueError(f"session {index} contains non-finite transfer values in active valid bins")
        responses[index, selected] = np.mean(stacked[:, selected], axis=0)
        usable_masks[index] = selected

    return optimize_system_alignment(
        first_grid,
        responses,
        active_masks=usable_masks,
        delay_candidates_ms=delay_candidates_ms,
        allow_polarity_inversion=allow_polarity_inversion,
        max_iterations=max_iterations,
    )
