"""Conservative microphone-position drift bounds for resumed measurements.

Coordinates are offsets from the immutable microphone position recorded at the
start of the measurement series. A single right-CDT marker cannot recover
speaker-specific path changes, so this module bounds their possible effect
instead of fabricating a delay correction.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .summation_context import SummationMeasurementContext


@dataclass(frozen=True)
class MicrophonePositionAssessment:
    """Position-derived uncertainty retained alongside unmodified arrival data."""

    status: str
    max_displacement_mm: float | None
    max_orientation_change_deg: float | None
    relative_path_uncertainty_ms: float | None
    correction_applied_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.status not in {"untracked", "within_5mm", "5_to_10mm"}:
            raise ValueError("unsupported microphone-position assessment status")
        for name in ("max_displacement_mm", "max_orientation_change_deg", "relative_path_uncertainty_ms"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0
            ):
                raise ValueError(f"{name} must be None or finite and non-negative")
        if self.correction_applied_ms != 0.0:
            raise ValueError("position-only assessment cannot apply an unsupported timing correction")


def assess_microphone_position_drift(
    contexts: tuple[SummationMeasurementContext, ...],
    *,
    sound_speed_m_s: float = 343.0,
) -> MicrophonePositionAssessment:
    """Bound relative path error from offsets measured against the initial position.

    The worst-case change in a pairwise path difference is at most 2*d, where
    d is the largest microphone displacement from the initial reference point.
    This is an uncertainty bound, not a correction to measured arrival times.
    """
    if not isinstance(contexts, tuple) or not contexts:
        raise ValueError("contexts must be a non-empty tuple of summation contexts")
    if any(not isinstance(item, SummationMeasurementContext) for item in contexts):
        raise TypeError("all contexts must be SummationMeasurementContext instances")
    if (isinstance(sound_speed_m_s, bool) or not isinstance(sound_speed_m_s, (int, float))
            or not math.isfinite(sound_speed_m_s) or sound_speed_m_s <= 0):
        raise ValueError("sound_speed_m_s must be finite and positive")

    offsets = tuple(item.microphone_position_offset_mm for item in contexts)
    orientations = tuple(item.microphone_position_orientation_deg for item in contexts)
    if all(value is None for value in offsets):
        return MicrophonePositionAssessment("untracked", None, None, None)
    if any(value is None for value in offsets) or any(value is None for value in orientations):
        raise ValueError("microphone position tracking must be present for every resumed measurement")
    if any(value is None for value in orientations):
        raise ValueError("microphone orientation tracking must be present for every resumed measurement")

    displacement = max(math.sqrt(sum(component * component for component in value)) for value in offsets)
    orientation_change = max(
        abs((component + 180.0) % 360.0 - 180.0)
        for value in orientations for component in value
    )
    if displacement > SummationMeasurementContext.POSITION_TOLERANCE_MM:
        raise ValueError(
            f"microphone moved {displacement:.1f} mm from the initial position "
            f"(limit {SummationMeasurementContext.POSITION_TOLERANCE_MM:.0f} mm); "
            "do not combine these sessions automatically"
        )
    if orientation_change > SummationMeasurementContext.ORIENTATION_TOLERANCE_DEG:
        raise ValueError(
            f"microphone orientation changed {orientation_change:.1f}° from the initial position "
            f"(limit {SummationMeasurementContext.ORIENTATION_TOLERANCE_DEG:.0f}°); "
            "repeat the affected measurements"
        )
    uncertainty_ms = 2.0 * (displacement / 1000.0) / float(sound_speed_m_s) * 1000.0
    status = "within_5mm" if displacement <= 5.0 else "5_to_10mm"
    return MicrophonePositionAssessment(
        status=status,
        max_displacement_mm=float(displacement),
        max_orientation_change_deg=float(orientation_change),
        relative_path_uncertainty_ms=float(uncertainty_ms),
    )
