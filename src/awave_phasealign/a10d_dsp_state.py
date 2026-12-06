"""Typed, explicitly user-confirmed Awave A10D DSP baseline state.

The application has no DSP read-back. Values in this model are therefore
entered/verified by the user and must never be described as hardware telemetry.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Mapping

from .global_optimizer import A10D_EMITTER_CHANNEL_GROUPS

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class A10DEmitterDSPState:
    """Absolute settings for one physical emitter; the sub uses outputs 7+8."""

    delay_ms: float
    polarity_deg: int
    phase_rotation_deg: int

    def __post_init__(self) -> None:
        if (isinstance(self.delay_ms, bool)
                or not isinstance(self.delay_ms, (int, float))
                or not math.isfinite(self.delay_ms)
                or not 0.0 <= self.delay_ms <= 15.0):
            raise ValueError("A10D delay_ms must be finite and within 0..15 ms")
        if type(self.polarity_deg) is not int or self.polarity_deg not in (0, 180):
            raise ValueError("A10D polarity_deg must be exactly 0 or 180")
        if (type(self.phase_rotation_deg) is not int
                or not 0 <= self.phase_rotation_deg <= 360
                or self.phase_rotation_deg % 6):
            raise ValueError("A10D Phase Rotation must be 0..360 degrees in 6-degree steps")


@dataclass(frozen=True)
class A10DDSPState:
    """Possibly partial baseline; completeness and user confirmation are explicit.

    emitters is indexed by physical emitter index 0..6, not DSP output number.
    The subwoofer is one physical emitter with a linked (7, 8) output group.
    Missing entries are unknown, never silently replaced with factory defaults.
    """

    emitters: tuple[tuple[int, A10DEmitterDSPState], ...] = ()
    user_confirmed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.emitters, tuple):
            raise TypeError("emitters must be a tuple")
        if not isinstance(self.user_confirmed, bool):
            raise TypeError("user_confirmed must be boolean")
        seen: set[int] = set()
        for item in self.emitters:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("emitter entries must be (physical_index, state) tuples")
            index, state = item
            if type(index) is not int or not 0 <= index < 7:
                raise ValueError("physical emitter index must be an integer from 0 through 6")
            if index in seen:
                raise ValueError(f"duplicate physical emitter index: {index}")
            if not isinstance(state, A10DEmitterDSPState):
                raise TypeError("each emitter requires an A10DEmitterDSPState")
            seen.add(index)

    @property
    def missing_emitter_indices(self) -> tuple[int, ...]:
        present = {index for index, _ in self.emitters}
        return tuple(index for index in range(7) if index not in present)

    @property
    def is_complete(self) -> bool:
        return not self.missing_emitter_indices

    def require_confirmed_complete(self) -> "A10DDSPState":
        if not self.user_confirmed:
            raise RuntimeError("DSP baseline is not explicitly user-confirmed")
        if not self.is_complete:
            raise RuntimeError(
                "DSP baseline is incomplete; unknown physical emitters: "
                + ", ".join(map(str, self.missing_emitter_indices))
            )
        return self

    def as_emitter_dict(self) -> dict[int, A10DEmitterDSPState]:
        return dict(self.emitters)

    def fingerprint(self) -> str:
        """Return a stable fingerprint of the complete physical DSP baseline."""
        self.require_confirmed_complete()
        payload = {
            "schema_version": SCHEMA_VERSION,
            "emitters": [
                {
                    "physical_index": index,
                    "delay_ms": float(state.delay_ms),
                    "polarity_deg": state.polarity_deg,
                    "phase_rotation_deg": state.phase_rotation_deg,
                }
                for index, state in sorted(self.emitters)
            ],
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        return "a10d-dsp-state-v1:" + hashlib.sha256(encoded).hexdigest()

    def to_snapshot_values(self) -> dict[str, int | float]:
        """Expand physical-emitter state into stable per-output snapshot keys."""
        self.require_confirmed_complete()
        values: dict[str, int | float] = {}
        for index, state in self.emitters:
            for channel in A10D_EMITTER_CHANNEL_GROUPS[index]:
                values[f"dsp.output_{channel}.delay_ms"] = float(state.delay_ms)
                values[f"dsp.output_{channel}.polarity_deg"] = state.polarity_deg
                values[f"dsp.output_{channel}.phase_rotation_deg"] = state.phase_rotation_deg
        return values

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "user_confirmed": self.user_confirmed,
            "emitters": [
                {
                    "physical_index": index,
                    "delay_ms": float(state.delay_ms),
                    "polarity_deg": state.polarity_deg,
                    "phase_rotation_deg": state.phase_rotation_deg,
                }
                for index, state in sorted(self.emitters)
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> "A10DDSPState":
        if not isinstance(payload, Mapping) or payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported A10D DSP state schema")
        raw_emitters = payload.get("emitters")
        if not isinstance(raw_emitters, list):
            raise ValueError("saved DSP emitters must be a list")
        parsed = []
        for raw in raw_emitters:
            if not isinstance(raw, Mapping):
                raise ValueError("saved DSP emitter entry must be an object")
            parsed.append((
                raw.get("physical_index"),
                A10DEmitterDSPState(
                    raw.get("delay_ms"),
                    raw.get("polarity_deg"),
                    raw.get("phase_rotation_deg"),
                ),
            ))
        confirmed = payload.get("user_confirmed")
        if not isinstance(confirmed, bool):
            raise ValueError("saved DSP user_confirmed must be boolean")
        return cls(tuple(parsed), confirmed)

    @classmethod
    def from_snapshot_values(
        cls, values: Mapping[str, object], *, user_confirmed: bool
    ) -> "A10DDSPState":
        """Build from a generic snapshot only when every required field exists."""
        if not isinstance(values, Mapping):
            raise TypeError("snapshot values must be a mapping")
        parsed = []
        for index, channels in enumerate(A10D_EMITTER_CHANNEL_GROUPS):
            channel = channels[0]
            keys = (
                f"dsp.output_{channel}.delay_ms",
                f"dsp.output_{channel}.polarity_deg",
                f"dsp.output_{channel}.phase_rotation_deg",
            )
            missing = [key for key in keys if key not in values]
            if missing:
                continue
            state = A10DEmitterDSPState(values[keys[0]], values[keys[1]], values[keys[2]])
            linked_complete = True
            for linked_channel in channels[1:]:
                linked_keys = (
                    f"dsp.output_{linked_channel}.delay_ms",
                    f"dsp.output_{linked_channel}.polarity_deg",
                    f"dsp.output_{linked_channel}.phase_rotation_deg",
                )
                if not all(key in values for key in linked_keys):
                    linked_complete = False
                    break
                linked = tuple(values[key] for key in linked_keys)
                if linked != (state.delay_ms, state.polarity_deg, state.phase_rotation_deg):
                    raise ValueError("linked subwoofer outputs 7 and 8 must have identical DSP state")
            if linked_complete:
                parsed.append((index, state))
        return cls(tuple(parsed), user_confirmed)