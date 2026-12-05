"""Explicit user-entered A10D crossover configuration.

Filter labels are stored verbatim: the application must not invent or silently
translate DSP filter types. This model validates configuration completeness;
it does not claim a verified acoustic transfer function for A10D filters.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence

from .global_optimizer import A10D_EMITTER_CHANNEL_GROUPS


@dataclass(frozen=True)
class CrossoverBranch:
    enabled: bool
    frequency_hz: float | None = None
    filter_type: str | None = None
    slope_db_oct: float | None = None

    def validate(self, name: str) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(f"{name}.enabled must be bool")
        values = (self.frequency_hz, self.filter_type, self.slope_db_oct)
        if not self.enabled:
            if any(value is not None for value in values):
                raise ValueError(f"disabled {name} must not contain active filter parameters")
            return
        if (isinstance(self.frequency_hz, bool)
                or not isinstance(self.frequency_hz, (int, float))
                or not math.isfinite(float(self.frequency_hz))
                or self.frequency_hz <= 0):
            raise ValueError(f"enabled {name} requires a positive finite frequency_hz")
        if not isinstance(self.filter_type, str) or not self.filter_type.strip():
            raise ValueError(f"enabled {name} requires the exact DSP filter_type label")
        if (isinstance(self.slope_db_oct, bool)
                or not isinstance(self.slope_db_oct, (int, float))
                or not math.isfinite(float(self.slope_db_oct))
                or self.slope_db_oct <= 0):
            raise ValueError(f"enabled {name} requires a positive finite slope_db_oct")


@dataclass(frozen=True)
class EmitterCrossover:
    """Digital HPF/LPF settings for one physical A10D emitter group."""
    channel_group: tuple[int, ...]
    hpf: CrossoverBranch
    lpf: CrossoverBranch

    def validate(self) -> None:
        if (not isinstance(self.channel_group, tuple)
                or any(type(channel) is not int for channel in self.channel_group)
                or self.channel_group not in A10D_EMITTER_CHANNEL_GROUPS):
            raise ValueError("channel_group must be one physical A10D emitter group")
        if not isinstance(self.hpf, CrossoverBranch) or not isinstance(self.lpf, CrossoverBranch):
            raise TypeError("hpf and lpf must be CrossoverBranch instances")
        self.hpf.validate("HPF")
        self.lpf.validate("LPF")
        if self.hpf.enabled and self.lpf.enabled and self.hpf.frequency_hz >= self.lpf.frequency_hz:
            raise ValueError("HPF frequency must be lower than LPF frequency")


def validate_system_crossovers(
    crossovers: Sequence[EmitterCrossover],
) -> tuple[EmitterCrossover, ...]:
    """Require one complete crossover record per physical emitter in A10D order."""
    if not isinstance(crossovers, Sequence) or isinstance(crossovers, (str, bytes)):
        raise TypeError("crossovers must be a sequence")
    if len(crossovers) != len(A10D_EMITTER_CHANNEL_GROUPS):
        raise ValueError("exactly seven crossover records are required")
    result = tuple(crossovers)
    for index, crossover in enumerate(result):
        if not isinstance(crossover, EmitterCrossover):
            raise TypeError(f"crossover record {index} must be EmitterCrossover")
        crossover.validate()
    groups = tuple(item.channel_group for item in result)
    if groups != A10D_EMITTER_CHANNEL_GROUPS:
        raise ValueError("crossover records must follow A10D groups (1,), (2,), ..., (7, 8)")
    return result
