"""REW-native seven-emitter input and A10D alignment optimization.

REW is the sole measurement source. This module accepts exported FRD/TXT
responses and routes their measured complex data into the existing system
optimizer. It performs no audio I/O, signal generation, microphone handling,
or capture-side calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .a10d_dsp_state import A10DDSPState
from .global_optimizer import (
    SystemAlignmentResult,
    optimize_system_alignment,
)
from .rew_exchange import RewFrequencyResponse, rew_response_to_frf


@dataclass(frozen=True)
class RewSystemMeasurements:
    """Seven REW measurement series in fixed A10D physical-emitter order.

    Order is CH1 left CDT, CH2 right CDT reference, CH3/4 front midbass,
    CH5/6 rear speakers, and linked CH7+8 subwoofer. Each series may contain
    one or more repeated REW FRD exports. All exports must use the same
    frequency grid, common SPL-relative level scale, microphone position, unchanged DSP
    baseline, and acoustic timing reference. This does not claim absolute SPL calibration.

    level_scale_confirmed is an explicit user assertion that REW did not apply
    per-measurement normalization and that playback level, microphone gain, and
    input gain stayed fixed. The SPL column alone does not prove absolute SPL calibration.

    timing_reference_confirmed is an explicit user assertion: every REW
    measurement was made with the same acoustic timing reference derived from
    the right CDT ES-02A (CH2). FRD phase alone cannot prove this provenance.
    """

    emitter_series: tuple[tuple[RewFrequencyResponse, ...], ...]
    common_context_fingerprint: str
    dsp_state: A10DDSPState
    timing_reference_confirmed: bool
    level_scale_confirmed: bool
    reference_emitter_index: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.emitter_series, tuple) or len(self.emitter_series) != 7:
            raise ValueError("exactly seven REW measurement series are required in A10D physical order")
        normalized: list[tuple[RewFrequencyResponse, ...]] = []
        for index, series in enumerate(self.emitter_series):
            if not isinstance(series, tuple) or not series:
                raise ValueError(f"emitter {index} must contain at least one REW FRD response")
            if any(not isinstance(item, RewFrequencyResponse) for item in series):
                raise TypeError(f"emitter {index} series must contain only RewFrequencyResponse values")
            if any(item.phase_deg is None for item in series):
                raise ValueError(f"emitter {index} has an FRD without measured phase")
            if any(item.level_kind != "spl_db" for item in series):
                raise ValueError(
                    f"emitter {index} must use REW SPL-column exports; "
                    "relative-transfer dB cannot safely weight different emitters"
                )
            normalized.append(tuple(series))
        if (not isinstance(self.common_context_fingerprint, str)
                or not self.common_context_fingerprint.strip()):
            raise ValueError("common_context_fingerprint must identify the shared REW measurement context")
        if not isinstance(self.timing_reference_confirmed, bool):
            raise TypeError("timing_reference_confirmed must be boolean")
        if not isinstance(self.level_scale_confirmed, bool):
            raise TypeError("level_scale_confirmed must be boolean")
        if not self.level_scale_confirmed:
            raise ValueError(
                "optimization requires confirmation that REW measurements share one fixed level scale "
                "with no per-measurement normalization or gain changes"
            )
        if not self.timing_reference_confirmed:
            raise ValueError(
                "optimization requires explicit confirmation that all REW measurements "
                "share the right CDT ES-02A acoustic timing reference"
            )
        if type(self.reference_emitter_index) is not int or self.reference_emitter_index != 1:
            raise ValueError("the REW measurement timing reference must be the right CDT ES-02A at physical index 1")
        if not isinstance(self.dsp_state, A10DDSPState):
            raise TypeError("dsp_state must be an A10DDSPState")
        self.dsp_state.require_confirmed_complete()

        reference_grid = normalized[0][0].frequencies_hz
        for emitter_index, series in enumerate(normalized):
            for repeat_index, response in enumerate(series):
                grid = response.frequencies_hz
                if (grid.shape != reference_grid.shape
                        or not np.allclose(grid, reference_grid, rtol=0.0, atol=1e-9)):
                    raise ValueError(
                        f"emitter {emitter_index} repeat {repeat_index} has a different REW frequency grid; "
                        "re-export all measurements with identical REW export settings"
                    )
        object.__setattr__(self, "emitter_series", tuple(normalized))

    @property
    def repeat_counts(self) -> tuple[int, ...]:
        """Number of REW repeats imported for each physical emitter."""
        return tuple(len(series) for series in self.emitter_series)

    @property
    def frequency_hz(self) -> np.ndarray:
        """Shared immutable frequency grid."""
        return self.emitter_series[0][0].frequencies_hz


def _prepare_optimizer_arrays(
    measurements: RewSystemMeasurements,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Average REW repeats without interpolation or extrapolation."""
    frequency = np.asarray(measurements.frequency_hz, dtype=np.float64)
    responses = np.zeros((7, len(frequency)), dtype=np.complex128)
    masks = np.zeros((7, len(frequency)), dtype=np.bool_)
    repeatability = np.zeros((7, len(frequency)), dtype=np.float64)
    has_repeats = any(count > 1 for count in measurements.repeat_counts)

    for emitter_index, series in enumerate(measurements.emitter_series):
        converted = [rew_response_to_frf(item) for item in series]
        common_valid = np.logical_and.reduce([item.valid_bins for item in converted])
        if np.count_nonzero(common_valid) < 3:
            raise ValueError(f"emitter {emitter_index} has fewer than three bins valid in every REW repeat")
        stack = np.stack([np.asarray(item.transfer, dtype=np.complex128) for item in converted])
        selected = stack[:, common_valid]
        if not np.all(np.isfinite(selected)):
            raise ValueError(f"emitter {emitter_index} contains non-finite complex REW data")
        scale = float(np.max(np.abs(selected)))
        if not np.isfinite(scale) or scale < 0.0:
            raise ValueError(f"emitter {emitter_index} has invalid measured response scale")
        if scale == 0.0:
            # A silent member of a rigid DSP group can still receive the
            # group's common correction. It contributes no optimizer evidence,
            # so leave its bins inactive rather than rejecting the entire set.
            continue
        mean_transfer = np.mean(selected / scale, axis=0) * scale
        responses[emitter_index, common_valid] = mean_transfer
        masks[emitter_index] = common_valid

        if len(converted) > 1:
            phase_vectors = np.stack([
                item.transfer[common_valid] / np.maximum(
                    np.abs(item.transfer[common_valid]), np.finfo(np.float64).tiny
                )
                for item in converted
            ])
            consistency = np.abs(np.mean(phase_vectors, axis=0))
            repeatability[emitter_index, common_valid] = np.clip(consistency, 0.0, 1.0)
        else:
            repeatability[emitter_index, common_valid] = 1.0

    return frequency, responses, masks, repeatability if has_repeats else None


def optimize_rew_system(
    measurements: RewSystemMeasurements,
    *,
    delay_candidates_ms: np.ndarray,
    allow_polarity_inversion: bool = True,
    max_iterations: int = 20,
    alignment_scope: str = "front_stage",
) -> SystemAlignmentResult:
    """Optimize eligible A10D emitters directly from REW FRD exports.

    Delay candidates are explicit corrections to the measured current DSP
    state; no undocumented A10D delay increment is assumed. Every emitter in
    the selected stage, including CH2, is eligible for DSP adjustment. The confirmed
    baseline delays are passed into the optimizer, which applies each relative
    correction and then a common offset only if needed to fit the legal
    0..15 ms range. The baseline fingerprint is retained for provenance.

    At least one REW FRD per emitter is accepted. When repeated exports exist,
    complex responses are averaged and circular phase consistency is supplied
    as a soft reliability weight. A single export is not represented as a
    repeatability measurement. REW per-bin coherence is not inferred.
    """
    if not isinstance(measurements, RewSystemMeasurements):
        raise TypeError("measurements must be a RewSystemMeasurements instance")
    if alignment_scope not in {"front_stage", "all_emitters", "front_midbass"}:
        raise ValueError("alignment_scope must be front_stage, front_midbass or all_emitters")
    frequency, responses, masks, repeatability = _prepare_optimizer_arrays(measurements)
    baseline_emitters = measurements.dsp_state.as_emitter_dict()
    baseline_delays = np.asarray(
        [baseline_emitters[index].delay_ms for index in range(7)],
        dtype=np.float64,
    )
    result = optimize_system_alignment(
        frequency,
        responses,
        active_masks=masks,
        delay_candidates_ms=np.asarray(delay_candidates_ms),
        current_delay_ms=baseline_delays,
        phase_repeatability=repeatability,
        allow_polarity_inversion=allow_polarity_inversion,
        max_iterations=max_iterations,
        alignment_scope=alignment_scope,
        adjustable_groups=(
            ((0, 1, 2, 3), (6,))
            if alignment_scope == "front_stage"
            else None
        ),
    )
    # The low-level solver returns net phase corrections. A10D controls
    # are absolute settings, so compose each correction with the confirmed
    # baseline before exposing the REW result to the application.
    absolute_emitters = []
    for index, recommendation in enumerate(result.emitters):
        baseline = baseline_emitters[index]
        correction_net_phase = (
            recommendation.phase_rotation_deg
            + (180 if recommendation.polarity_inverted else 0)
        ) % 360
        if correction_net_phase == 0:
            # Preserve the exact confirmed switch positions, including the
            # UI-distinct but phase-equivalent 360-degree rotation setting.
            target_polarity = baseline.polarity_deg == 180
            target_rotation = baseline.phase_rotation_deg
        elif allow_polarity_inversion:
            baseline_net_phase = (
                baseline.phase_rotation_deg + baseline.polarity_deg
            ) % 360
            target_net_phase = (baseline_net_phase + correction_net_phase) % 360
            target_polarity = target_net_phase >= 180
            target_rotation = int(
                (target_net_phase - 180) if target_polarity else target_net_phase
            )
        else:
            # When polarity changes are prohibited, preserve the baseline
            # switch position and realize the complete correction by rotation.
            target_polarity = baseline.polarity_deg == 180
            target_rotation = int(
                (baseline.phase_rotation_deg + correction_net_phase) % 360
            )
        absolute_emitters.append(replace(
            recommendation,
            phase_rotation_deg=target_rotation,
            polarity_inverted=target_polarity,
        ))

    return replace(
        result,
        emitters=tuple(absolute_emitters),
        source_dsp_state_fingerprint=measurements.dsp_state.fingerprint(),
        source_measurement_context_fingerprint=measurements.common_context_fingerprint,
    )
