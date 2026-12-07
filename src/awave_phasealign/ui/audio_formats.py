"""Selection policy for driver-confirmed audio formats."""
from __future__ import annotations

from ..audio_backend import AudioFormat


def format_options(formats, direction: str) -> tuple[AudioFormat, ...]:
    """Filter and rank only formats actually accepted by the endpoint driver."""
    if direction not in {"input", "output"}:
        raise ValueError("direction must be 'input' or 'output'")
    unique = set()
    for item in formats:
        if not isinstance(item, AudioFormat):
            raise TypeError("formats must contain AudioFormat values")
        if direction == "output" and (item.channels != 2 or item.dtype != "float32"):
            continue
        unique.add(item)
    return tuple(sorted(unique, key=lambda item: (
        item.sample_rate != 48_000,
        item.sample_rate != 44_100,
        item.channels != (1 if direction == "input" else 2),
        item.channels,
        item.dtype != "float32",
        item.exclusive,
    )))


def format_label(audio_format: AudioFormat) -> str:
    mode = "WASAPI Exclusive" if audio_format.exclusive else "Shared"
    return f"{audio_format.sample_rate:,} Hz · {audio_format.channels} ch · {audio_format.dtype} · {mode}"


def input_channel_options(audio_format: AudioFormat) -> tuple[tuple[int, str], ...]:
    """Return explicit zero-based capture channels with human-readable labels."""
    if not isinstance(audio_format, AudioFormat):
        raise TypeError("audio_format must be an AudioFormat")
    if audio_format.channels < 1:
        raise ValueError("audio format must expose at least one input channel")
    return tuple(
        (index, f"Входной канал {index + 1}")
        for index in range(audio_format.channels)
    )
