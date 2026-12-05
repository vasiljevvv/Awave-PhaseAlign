"""Pre-measurement fixed playback-level calibration.

This module selects a playback amplitude before a measurement series. It is
not an AGC: the returned level must remain unchanged for the marker/sweep
protocol and all repeats. It does not infer SPL or guarantee loudspeaker safety.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
import math


@dataclass(frozen=True)
class LevelCalibrationConfig:
    """Bounded search policy; levels are digital dBFS peak amplitudes."""
    initial_level_dbfs: float = -36.0
    min_level_dbfs: float = -48.0
    max_level_dbfs: float = -12.0
    step_db: float = 3.0
    target_peak_min_dbfs: float = -24.0
    target_peak_max_dbfs: float = -9.0
    min_snr_db: float = 20.0
    max_clipping_fraction: float = 1e-5
    max_probes: int = 13

    def validate(self) -> None:
        values = (
            self.initial_level_dbfs, self.min_level_dbfs, self.max_level_dbfs,
            self.step_db, self.target_peak_min_dbfs, self.target_peak_max_dbfs,
            self.min_snr_db, self.max_clipping_fraction,
        )
        if not all(math.isfinite(v) for v in values):
            raise ValueError("calibration settings must be finite")
        if not self.min_level_dbfs <= self.initial_level_dbfs <= self.max_level_dbfs:
            raise ValueError("initial level must be inside the configured playback bounds")
        if self.min_level_dbfs >= self.max_level_dbfs or self.step_db <= 0:
            raise ValueError("playback bounds and step size are invalid")
        if self.max_level_dbfs > 0 or self.target_peak_max_dbfs > 0:
            raise ValueError("digital playback and target capture peaks cannot exceed 0 dBFS")
        if self.target_peak_min_dbfs >= self.target_peak_max_dbfs:
            raise ValueError("target capture peak range is invalid")
        if self.min_snr_db < 0 or not 0 <= self.max_clipping_fraction < 1:
            raise ValueError("SNR or clipping threshold is invalid")
        if not isinstance(self.max_probes, int) or isinstance(self.max_probes, bool) or self.max_probes < 1:
            raise ValueError("max_probes must be a positive integer")


@dataclass(frozen=True)
class LevelProbeReport:
    playback_level_dbfs: float
    captured_peak_dbfs: float
    signal_rms_dbfs: float
    noise_rms_dbfs: float
    snr_db: float
    clipping_fraction: float
    stable: bool

    def validate(self) -> None:
        numeric = (
            self.playback_level_dbfs, self.captured_peak_dbfs,
            self.signal_rms_dbfs, self.noise_rms_dbfs, self.snr_db,
            self.clipping_fraction,
        )
        if not all(math.isfinite(v) for v in numeric):
            raise ValueError("probe report values must be finite")
        if self.playback_level_dbfs > 0 or self.captured_peak_dbfs > 0:
            raise ValueError("digital playback and captured peaks cannot exceed 0 dBFS")
        if self.signal_rms_dbfs > 0 or self.noise_rms_dbfs > 0:
            raise ValueError("RMS levels cannot exceed 0 dBFS")
        if not 0 <= self.clipping_fraction <= 1:
            raise ValueError("clipping_fraction must be in [0, 1]")
        if not isinstance(self.stable, bool):
            raise ValueError("stable must be boolean")


@dataclass(frozen=True)
class LevelCalibrationResult:
    accepted: bool
    selected_level_dbfs: float | None
    reports: tuple[LevelProbeReport, ...]
    reasons: tuple[str, ...]
    context_fingerprint: str

    @property
    def probe_count(self) -> int:
        return len(self.reports)


def calibration_is_reusable(
    result: LevelCalibrationResult, *, context_fingerprint: str
) -> bool:
    """A calibration is reusable only for the exact non-empty context key."""
    if not isinstance(context_fingerprint, str) or not context_fingerprint.strip():
        raise ValueError("context_fingerprint must be a non-empty string")
    return (
        result.accepted
        and result.selected_level_dbfs is not None
        and result.context_fingerprint == context_fingerprint
    )


def calibrate_playback_level(
    probe: Callable[[float], LevelProbeReport],
    *,
    context_fingerprint: str,
    config: LevelCalibrationConfig = LevelCalibrationConfig(),
) -> LevelCalibrationResult:
    """Probe at bounded levels until a stable, unclipped level meets both gates.

    The probe must play a short, band-limited calibration signal at the requested
    digital peak level and return capture statistics. The caller is responsible
    for explicit routing confirmation and the intended active speaker band.
    This function never changes microphone gain or system volume.
    """
    config.validate()
    if not isinstance(context_fingerprint, str) or not context_fingerprint.strip():
        raise ValueError("context_fingerprint must be a non-empty string")

    level = config.initial_level_dbfs
    reports: list[LevelProbeReport] = []
    reasons: list[str] = []
    for _ in range(config.max_probes):
        report = probe(level)
        if not isinstance(report, LevelProbeReport):
            raise TypeError("probe must return LevelProbeReport")
        report.validate()
        if not math.isclose(report.playback_level_dbfs, level, abs_tol=1e-6):
            raise ValueError("probe report playback level does not match requested level")
        reports.append(report)

        clipped = report.clipping_fraction > config.max_clipping_fraction
        too_high = report.captured_peak_dbfs > config.target_peak_max_dbfs
        in_peak_window = (
            config.target_peak_min_dbfs
            <= report.captured_peak_dbfs
            <= config.target_peak_max_dbfs
        )
        adequate_snr = report.snr_db >= config.min_snr_db
        if clipped or too_high:
            reasons.append("capture level is too high or clipping")
            next_level = level - config.step_db
        elif not report.stable:
            reasons.append("capture level is unstable; check the input device and disable AGC")
            break
        elif in_peak_window and adequate_snr:
            return LevelCalibrationResult(
                True, level, tuple(reports), (), context_fingerprint
            )
        elif in_peak_window:
            reasons.append("SNR is inadequate despite an in-range capture peak")
            break
        elif report.captured_peak_dbfs < config.target_peak_min_dbfs:
            reasons.append("capture peak is below the target")
            next_level = level + config.step_db
        else:
            reasons.append("capture does not satisfy the configured level window")
            break

        if next_level < config.min_level_dbfs or next_level > config.max_level_dbfs:
            reasons.append("no acceptable level exists inside the configured playback bounds")
            break
        level = next_level

    if len(reports) >= config.max_probes:
        reasons.append("maximum calibration probe count reached")
    return LevelCalibrationResult(
        False, None, tuple(reports), tuple(dict.fromkeys(reasons)), context_fingerprint
    )
