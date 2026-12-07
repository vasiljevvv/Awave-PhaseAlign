"""Audio backend contracts shared by the Windows adapter and tests.

No device discovery or operating-system calls live in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class AudioDevice:
    """An audio endpoint in the current PortAudio enumeration.

    Device and host API indexes are ephemeral and must be refreshed after
    device changes or application restart.
    """
    device_index: int
    host_api_index: int
    name: str
    host_api: str
    max_input_channels: int
    max_output_channels: int
    default_sample_rate: float
    is_default_input: bool
    is_default_output: bool

    @property
    def transient_id(self) -> str:
        """Current PortAudio index pair; valid only for the current enumeration."""
        return f"pa:{self.host_api_index}:{self.device_index}"

    @property
    def identity_key(self) -> str:
        """Best-effort endpoint fingerprint independent of enumeration indexes.

        PortAudio does not expose a persistent Windows endpoint ID. Identical
        descriptors can therefore collide and must not be treated as unique.
        """
        return repr((
            self.host_api.casefold().strip(),
            self.name.casefold().strip(),
            self.max_input_channels,
            self.max_output_channels,
            round(self.default_sample_rate, 3),
        ))


@dataclass(frozen=True)
class AudioFormat:
    sample_rate: int
    channels: int
    dtype: str = "float32"
    exclusive: bool = False

    def validate(self, *, max_channels: int, allow_integer: bool = True) -> None:
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int):
            raise ValueError("sample_rate must be an integer")
        if self.sample_rate < 8_000:
            raise ValueError("sample_rate must be at least 8000 Hz")
        if isinstance(self.channels, bool) or not isinstance(self.channels, int):
            raise ValueError("channels must be an integer")
        if not (1 <= self.channels <= max_channels):
            raise ValueError("requested channel count is not available on this endpoint")
        if self.dtype not in {"float32", "int16", "int32"}:
            raise ValueError("stream dtype must be float32, int16, or int32")
        if not allow_integer and self.dtype != "float32":
            raise ValueError("playback currently requires float32 stream samples")
        if not isinstance(self.exclusive, bool):
            raise ValueError("exclusive must be bool")


@dataclass(frozen=True)
class AudioBlock:
    """One copied input callback block with PortAudio timing and status."""
    samples: np.ndarray
    adc_time_s: float
    callback_time_s: float
    input_overflow: bool
    status_text: str

    def __post_init__(self) -> None:
        samples = np.asarray(self.samples)
        if samples.ndim != 2 or samples.shape[1] < 1 or samples.dtype != np.float32:
            raise ValueError("audio block must be a non-empty-channel 2D float32 array")
        # Preserve raw callback data; non-finite values are a measurement
        # quality failure and are checked outside the real-time callback.
        immutable = np.frombuffer(samples.tobytes(order="C"), dtype=np.float32)
        object.__setattr__(self, "samples", immutable.reshape(samples.shape))


@dataclass(frozen=True)
class CaptureDiagnostics:
    callback_input_overflows: int
    dropped_blocks: int
    callback_errors: tuple[str, ...]


@dataclass(frozen=True)
class PlaybackDiagnostics:
    output_underflows: int
    first_output_dac_time_s: float | None
    frames_submitted: int
    total_frames: int
    completed: bool
    callback_errors: tuple[str, ...]


class CaptureSession(Protocol):
    def start(self) -> None: ...
    def read(self, timeout: float | None = None) -> AudioBlock: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
    @property
    def diagnostics(self) -> CaptureDiagnostics: ...


class PlaybackSession(Protocol):
    def start(self) -> None: ...
    def wait(self, timeout: float | None = None) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
    @property
    def diagnostics(self) -> PlaybackDiagnostics: ...


class AudioBackend(Protocol):
    def list_devices(self) -> tuple[AudioDevice, ...]: ...
    def probe_input_formats(
        self, device: AudioDevice, *, sample_rates: tuple[int, ...] | None = None,
    ) -> tuple[AudioFormat, ...]: ...
    def probe_output_formats(
        self, device: AudioDevice, *, sample_rates: tuple[int, ...] | None = None,
    ) -> tuple[AudioFormat, ...]: ...
    def open_input(
        self, device: AudioDevice, audio_format: AudioFormat, *,
        queue_blocks: int = 256,
    ) -> CaptureSession: ...
    def open_output(
        self, device: AudioDevice, audio_format: AudioFormat, samples: np.ndarray,
    ) -> PlaybackSession: ...
