"""User-described acoustic crossover boundaries for each physical emitter.

These records describe the acoustic response, not the DSP menu settings.
Nominal HPF/LPF values never substitute for the measured complex response.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import math

from .global_optimizer import A10D_EMITTER_CHANNEL_GROUPS


@dataclass(frozen=True)
class AcousticCrossoverBranch:
    """One acoustic HPF or LPF boundary.

    present=False means no intentional acoustic boundary is declared.
    For a present boundary, the user supplies its acoustic frequency and exact
    descriptive response label. Use response_type="unknown" and omit the
    slope when the acoustic shape is not known reliably.
    """
    present: bool
    frequency_hz: float | None = None
    response_type: str | None = None
    slope_db_oct: float | None = None

    def validate(self, name: str) -> None:
        if not isinstance(self.present, bool):
            raise TypeError(f"{name}.present must be bool")
        values = (self.frequency_hz, self.response_type, self.slope_db_oct)
        if not self.present:
            if any(value is not None for value in values):
                raise ValueError(f"absent acoustic {name} must not contain boundary parameters")
            return
        if (isinstance(self.frequency_hz, bool)
                or not isinstance(self.frequency_hz, (int, float))
                or not math.isfinite(float(self.frequency_hz))
                or self.frequency_hz <= 0):
            raise ValueError(f"present acoustic {name} requires a positive finite frequency_hz")
        if not isinstance(self.response_type, str) or not self.response_type.strip():
            raise ValueError(f"present acoustic {name} requires a response_type label")
        if self.slope_db_oct is None:
            if self.response_type.strip().casefold() != "unknown":
                raise ValueError(
                    f"acoustic {name} requires slope_db_oct unless response_type is 'unknown'"
                )
        elif (isinstance(self.slope_db_oct, bool)
              or not isinstance(self.slope_db_oct, (int, float))
              or not math.isfinite(float(self.slope_db_oct))
              or self.slope_db_oct <= 0):
            raise ValueError(f"acoustic {name}.slope_db_oct must be positive and finite")


@dataclass(frozen=True)
class EmitterAcousticCrossover:
    """User description of actual acoustic HPF/LPF boundaries for one emitter."""
    channel_group: tuple[int, ...]
    hpf: AcousticCrossoverBranch
    lpf: AcousticCrossoverBranch

    def validate(self) -> None:
        if (not isinstance(self.channel_group, tuple)
                or any(type(channel) is not int for channel in self.channel_group)
                or self.channel_group not in A10D_EMITTER_CHANNEL_GROUPS):
            raise ValueError("channel_group must be one physical A10D emitter group")
        if (not isinstance(self.hpf, AcousticCrossoverBranch)
                or not isinstance(self.lpf, AcousticCrossoverBranch)):
            raise TypeError("hpf and lpf must be AcousticCrossoverBranch instances")
        self.hpf.validate("HPF")
        self.lpf.validate("LPF")
        if (self.hpf.present and self.lpf.present
                and self.hpf.frequency_hz >= self.lpf.frequency_hz):
            raise ValueError("acoustic HPF frequency must be lower than acoustic LPF frequency")


def validate_system_acoustic_crossovers(
    crossovers: Sequence[EmitterAcousticCrossover],
) -> tuple[EmitterAcousticCrossover, ...]:
    """Require one acoustic-boundary record per physical emitter in A10D order."""
    if not isinstance(crossovers, Sequence) or isinstance(crossovers, (str, bytes)):
        raise TypeError("acoustic_crossovers must be a sequence")
    if len(crossovers) != len(A10D_EMITTER_CHANNEL_GROUPS):
        raise ValueError("exactly seven acoustic crossover records are required")
    result = tuple(crossovers)
    for index, crossover in enumerate(result):
        if not isinstance(crossover, EmitterAcousticCrossover):
            raise TypeError(f"acoustic crossover record {index} must be EmitterAcousticCrossover")
        crossover.validate()
    groups = tuple(item.channel_group for item in result)
    if groups != A10D_EMITTER_CHANNEL_GROUPS:
        raise ValueError(
            "acoustic crossover records must follow A10D groups "
            "(1,), (2,), ..., (7, 8)"
        )
    return result


def acoustic_crossover_fingerprint(
    crossovers: Sequence[EmitterAcousticCrossover],
) -> str:
    """Stable SHA-256 identity for the exact acoustic-boundary configuration."""
    validated = validate_system_acoustic_crossovers(crossovers)
    def branch_payload(branch: AcousticCrossoverBranch) -> dict[str, object]:
        return {
            "present": branch.present,
            "frequency_hz": None if branch.frequency_hz is None else float(branch.frequency_hz),
            "response_type": branch.response_type,
            "slope_db_oct": None if branch.slope_db_oct is None else float(branch.slope_db_oct),
        }

    canonical = [
        {
            "channel_group": list(item.channel_group),
            "hpf": branch_payload(item.hpf),
            "lpf": branch_payload(item.lpf),
        }
        for item in validated
    ]
    payload = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
