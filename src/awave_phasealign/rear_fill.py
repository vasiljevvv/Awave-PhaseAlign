"""Evidence-based policy for rear speakers in a front-stage SQ car system.

The policy is deliberately conservative: rear channels are not treated as
equal-priority front-stage sources. Numerical settings are starting points,
not universal DSP prescriptions. Listening-seat verification remains required.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RearFillPolicy:
    """Front-seat stereo rear-fill policy, distinct from rear-seat playback."""

    mode: str = "front_stage_ambience"
    default_state_during_front_alignment: str = "muted"
    initial_attenuation_db: float = 15.0
    minimum_attenuation_db: float = 10.0
    maximum_attenuation_db: float = 20.0
    high_frequency_content: str = "assess_before_reduction"
    delay_policy: str = "shared_non_geometric_rear_fill_offset"
    initial_additional_delay_ms: float = 3.0
    front_stage_optimizer_weight: float = 0.0
    requires_driver_seat_listening_check: bool = True
    supports_separate_rear_passenger_profile: bool = True

    def __post_init__(self) -> None:
        if self.mode != "front_stage_ambience":
            raise ValueError("unsupported rear-fill mode")
        if self.default_state_during_front_alignment != "muted":
            raise ValueError("rear channels must be muted during front-stage alignment")
        values = (
            self.initial_attenuation_db,
            self.minimum_attenuation_db,
            self.maximum_attenuation_db,
            self.front_stage_optimizer_weight,
            self.initial_additional_delay_ms,
        )
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(float(v)) for v in values):
            raise ValueError("rear-fill numeric policy values must be finite")
        if not (0 < self.minimum_attenuation_db
                <= self.initial_attenuation_db
                <= self.maximum_attenuation_db):
            raise ValueError("attenuation range must contain the initial setting")
        if not 0.0 <= self.initial_additional_delay_ms <= 3.0:
            raise ValueError("rear-fill additional delay must be within 0..3 ms")
        if self.front_stage_optimizer_weight != 0.0:
            raise ValueError("rear fill must not contribute to front-stage optimizer objective")
        if self.high_frequency_content != "assess_before_reduction":
            raise ValueError("rear-fill high-frequency content must be assessed before any reduction")
        if self.delay_policy != "shared_non_geometric_rear_fill_offset":
            raise ValueError("rear-fill delay must use a shared non-geometric offset")


DEFAULT_REAR_FILL_POLICY = RearFillPolicy()
