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
