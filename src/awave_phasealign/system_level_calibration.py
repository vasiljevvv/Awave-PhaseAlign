"""Orchestrate marker and per-emitter level calibration for an A10D system.

The reference marker is calibrated once on the fixed right CDT reference.
Each physical emitter gets its own sweep level. This module does not perform
audio I/O or control DSP routing; confirmation callbacks must obtain the user's
fresh confirmation immediately before each probe.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .summation_context import SummationMeasurementContext

from .level_calibration import (
    LevelCalibrationConfig,
    LevelCalibrationResult,
    LevelProbeReport,
    calibrate_playback_level,
)


@dataclass(frozen=True)
class EmitterLevelTarget:
    """One physical emitter and the exact context used for its sweep probe."""
    emitter_id: str
    channels: tuple[int, ...]
    context_fingerprint: str

    def validate(self) -> None:
        if not isinstance(self.emitter_id, str) or not self.emitter_id.strip():
            raise ValueError("emitter_id must be a non-empty string")
        if not isinstance(self.context_fingerprint, str) or not self.context_fingerprint.strip():
            raise ValueError("emitter context_fingerprint must be non-empty")
        if not isinstance(self.channels, tuple) or not self.channels:
            raise ValueError("channels must be a non-empty tuple")
        if any(not isinstance(ch, int) or isinstance(ch, bool) or ch not in range(1, 9)
               for ch in self.channels):
            raise ValueError("A10D emitter channels must be integers from 1 through 8")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError("emitter channels must be unique")
        if tuple(sorted(self.channels)) != self.channels:
            raise ValueError("emitter channels must be sorted")
        allowed_groups = {
            (1,), (2,), (3,), (4,), (5,), (6,), (7, 8),
        }
        if self.channels not in allowed_groups:
            raise ValueError(
                "A10D calibration targets must be one physical output channel "
                "or the linked subwoofer pair (7, 8)"
            )


@dataclass(frozen=True)
class SystemLevelCalibrationResult:
    marker: LevelCalibrationResult | None
    sweep_results: tuple[tuple[str, LevelCalibrationResult], ...]
    reasons: tuple[str, ...]
    summation_context: SummationMeasurementContext | None = None

    @property
    def accepted(self) -> bool:
        return (
            self.summation_context is not None
            and self.marker is not None
            and self.marker.accepted
            and self.marker.selected_level_dbfs is not None
            and abs(self.marker.selected_level_dbfs - self.summation_context.reference_marker_level_dbfs) <= 1e-6
            and len(self.sweep_results) > 0
            and all(result.accepted for _, result in self.sweep_results)
            and not self.reasons
        )

    def sweep_for(self, emitter_id: str) -> LevelCalibrationResult:
        for key, result in self.sweep_results:
            if key == emitter_id:
                return result
        raise KeyError(emitter_id)


def calibrate_system_levels(
    *,
    marker_probe: Callable[[float], LevelProbeReport],
    sweep_probe: Callable[[EmitterLevelTarget, float], LevelProbeReport],
    confirm_marker_routing: Callable[[], bool],
    confirm_sweep_routing: Callable[[EmitterLevelTarget], bool],
    marker_context_fingerprint: str,
    summation_context: SummationMeasurementContext,
    emitters: Sequence[EmitterLevelTarget],
    marker_config: LevelCalibrationConfig = LevelCalibrationConfig(),
    sweep_config: LevelCalibrationConfig = LevelCalibrationConfig(),
) -> SystemLevelCalibrationResult:
    """Calibrate the fixed right-CDT marker, then every physical emitter sweep.

    The marker-routing callback is called before the first acoustic probe.
    The sweep-routing callback is called separately immediately before each
    emitter's probes, allowing the user to change manual mute/routing safely
    between emitters. A declined or invalid confirmation stops the sequence.
    The marker is calibrated once; sweep levels are independently selected.
    Probe callbacks must use band-limited test signals appropriate to the
    active driver/crossover band and return capture statistics at the requested
    digital playback level.
    """
    if not isinstance(marker_context_fingerprint, str) or not marker_context_fingerprint.strip():
        raise ValueError("marker_context_fingerprint must be a non-empty string")
    if not isinstance(summation_context, SummationMeasurementContext):
        raise TypeError("summation_context must be a SummationMeasurementContext")
    if marker_context_fingerprint != summation_context.playback_level_reference_fingerprint:
        raise ValueError("marker calibration context must match the shared playback-level reference fingerprint")
    if not callable(confirm_marker_routing) or not callable(confirm_sweep_routing):
        raise TypeError("routing confirmation callbacks must be callable")
    if not isinstance(emitters, Sequence) or isinstance(emitters, (str, bytes)) or not emitters:
        raise ValueError("at least one emitter target is required")

    marker_config.validate()
    sweep_config.validate()
    ids: set[str] = set()
    used_channels: set[int] = set()
    for target in emitters:
        if not isinstance(target, EmitterLevelTarget):
            raise TypeError("emitters must contain EmitterLevelTarget values")
        target.validate()
        if target.emitter_id in ids:
            raise ValueError("emitter_id values must be unique")
        if used_channels.intersection(target.channels):
            raise ValueError("one A10D output channel cannot belong to multiple emitters")
        ids.add(target.emitter_id)
        used_channels.update(target.channels)

    marker_confirmed = confirm_marker_routing()
    if not isinstance(marker_confirmed, bool):
        raise ValueError("marker routing confirmation callback must return boolean")
    if not marker_confirmed:
        return SystemLevelCalibrationResult(
            None, (), ("right CDT reference-marker routing was not confirmed",), summation_context
        )

    marker = calibrate_playback_level(
        marker_probe,
        context_fingerprint=marker_context_fingerprint,
        config=marker_config,
    )
    if not marker.accepted:
        return SystemLevelCalibrationResult(
            marker, (), ("reference marker calibration failed: " + "; ".join(marker.reasons),), summation_context
        )

    if marker.selected_level_dbfs is None or abs(
        marker.selected_level_dbfs - summation_context.reference_marker_level_dbfs
    ) > 1e-6:
        return SystemLevelCalibrationResult(
            marker, (), ("reference marker calibration level differs from shared summation context",),
            summation_context,
        )

    sweep_results: list[tuple[str, LevelCalibrationResult]] = []
    reasons: list[str] = []
    for target in emitters:
        confirmed = confirm_sweep_routing(target)
        if not isinstance(confirmed, bool):
            raise ValueError(
                f"sweep routing confirmation for {target.emitter_id} must return boolean"
            )
        if not confirmed:
            reasons.append(f"sweep routing was not confirmed for {target.emitter_id}; remaining calibration stopped")
            break

        result = calibrate_playback_level(
            lambda level, selected=target: sweep_probe(selected, level),
            context_fingerprint=target.context_fingerprint,
            config=sweep_config,
        )
        sweep_results.append((target.emitter_id, result))
        if not result.accepted:
            reasons.append(
                f"{target.emitter_id} sweep calibration failed: " + "; ".join(result.reasons)
            )

    if len(sweep_results) != len(emitters) and not reasons:
        reasons.append("system sweep calibration is incomplete")
    return SystemLevelCalibrationResult(
        marker, tuple(sweep_results), tuple(reasons), summation_context
    )
