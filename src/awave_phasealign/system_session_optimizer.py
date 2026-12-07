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

    Physical time alignment is established first from repeated microphone-arrival
    measurements of all seven emitters against the shared right-CDT acoustic marker.
    No manual distances or geometry-derived delay estimates are used. After the absolute
    A10D delays are applied, all seven emitters must be measured again with the new DSP
    fingerprint before this optimizer adjusts polarity and discrete Phase Rotation.
