"""Windows audio I/O through PortAudio's WASAPI host API.

The adapter enumerates Windows audio endpoints rather than microphone models.
All device indexes are transient. Hardware behavior still requires Windows
11 validation with real endpoints.
"""
from __future__ import annotations

import math
import platform
import queue
import threading
import sys
import time
from typing import Any

import numpy as np

from .audio_backend import (
    AudioBlock, AudioDevice, AudioFormat, CaptureDiagnostics, PlaybackDiagnostics,
)

DEFAULT_SAMPLE_RATES = (
    8_000, 11_025, 16_000, 22_050, 24_000, 32_000,
    44_100, 48_000, 88_200, 96_000, 176_400, 192_000,
)


class AudioBackendError(RuntimeError):
    """Audio endpoint discovery, negotiation, or stream failure."""


def _is_wasapi(host_api: str) -> bool:
    return "wasapi" in host_api.casefold()


def _status_flag(status: Any, name: str) -> bool:
    try:
        return bool(getattr(status, name))
    except Exception:
        return False


class _CaptureSession:
    def __init__(self, sd: Any, stream: Any, *, queue_blocks: int) -> None:
        self._sd = sd
        self._stream = stream
        self._queue: queue.Queue[AudioBlock] = queue.Queue(maxsize=queue_blocks)
        self._lock = threading.Lock()
        self._overflows = 0
        self._dropped = 0
        self._errors: list[str] = []
        self._closed = False

    def callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        try:
            if frames != indata.shape[0] or frames < 1:
                raise ValueError("PortAudio input frame count does not match the callback buffer")
            overflow = _status_flag(status, "input_overflow")
            adc_time = float(time_info.inputBufferAdcTime)
            callback_time = float(time_info.currentTime)
            if not math.isfinite(adc_time) or not math.isfinite(callback_time):
                raise ValueError("PortAudio returned non-finite capture timestamps")
            if indata.dtype == np.float32:
                normalized = indata
            elif indata.dtype == np.int16:
                normalized = indata.astype(np.float32) / 32_768.0
            elif indata.dtype == np.int32:
                normalized = indata.astype(np.float32) / 2_147_483_648.0
            else:
                raise ValueError(f"unsupported capture callback dtype: {indata.dtype}")
            block = AudioBlock(
                samples=normalized,
                adc_time_s=adc_time,
                callback_time_s=callback_time,
                input_overflow=overflow,
                status_text=str(status) if status else "",
            )
            with self._lock:
                if overflow:
                    self._overflows += 1
            try:
                self._queue.put_nowait(block)
            except queue.Full:
                with self._lock:
                    self._dropped += 1
        except Exception as exc:
            with self._lock:
                self._errors.append(f"{type(exc).__name__}: {exc}")
            raise self._sd.CallbackAbort

    def start(self) -> None:
        self._stream.start()

    def read(self, timeout: float | None = None) -> AudioBlock:
        return self._queue.get(timeout=timeout)

    def stop(self) -> None:
        if self._stream.active:
            self._stream.stop()

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.stop()
        finally:
            self._stream.close()
            self._closed = True

    @property
    def diagnostics(self) -> CaptureDiagnostics:
        with self._lock:
            return CaptureDiagnostics(
                callback_input_overflows=self._overflows,
                dropped_blocks=self._dropped,
                callback_errors=tuple(self._errors),
            )


class _PlaybackSession:
    def __init__(self, sd: Any, stream: Any, sample_count: int) -> None:
        self._sd = sd
        self._stream = stream
        self._sample_count = sample_count
        self._cursor = 0
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._underflows = 0
        self._first_dac_time: float | None = None
        self._first_dac_time_seen = False
        self._errors: list[str] = []
        self._closed = False
        self._samples: np.ndarray | None = None

    def callback(self, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        try:
            if frames != outdata.shape[0] or frames < 1:
                raise ValueError("PortAudio output frame count does not match the callback buffer")
            if _status_flag(status, "output_underflow"):
                with self._lock:
                    self._underflows += 1
            if not self._first_dac_time_seen:
                self._first_dac_time_seen = True
                first_time = float(time_info.outputBufferDacTime)
                if not math.isfinite(first_time):
                    raise ValueError("PortAudio returned a non-finite first output DAC timestamp")
                self._first_dac_time = first_time
            remaining = self._sample_count - self._cursor
            count = min(frames, max(remaining, 0))
            outdata.fill(0.0)
            if count:
                outdata[:count] = self._samples[self._cursor:self._cursor + count]
                self._cursor += count
            if self._cursor >= self._sample_count:
                self._done.set()
                raise self._sd.CallbackStop
        except self._sd.CallbackStop:
            raise
        except Exception as exc:
            with self._lock:
                self._errors.append(f"{type(exc).__name__}: {exc}")
            self._done.set()
            raise self._sd.CallbackAbort

    def attach_samples(self, samples: np.ndarray) -> None:
        self._samples = samples

    def start(self) -> None:
        self._stream.start()

    def wait(self, timeout: float | None = None) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        if not self._done.wait(timeout):
            raise TimeoutError("audio playback callback did not finish before timeout")
        # CallbackStop requests a graceful stop after the final output buffer.
        # The callback event alone is too early: the DAC may still be playing
        # that final buffer. Wait for PortAudio to report the stream inactive.
        while self._stream.active:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("audio output stream did not drain before timeout")
            time.sleep(0.002)
        with self._lock:
            if self._errors:
                raise AudioBackendError("; ".join(self._errors))
            if self._cursor < self._sample_count:
                raise AudioBackendError("playback stopped before the complete signal was submitted")

    def stop(self) -> None:
        if self._stream.active:
            self._stream.stop()
        self._done.set()

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.stop()
        finally:
            self._stream.close()
            self._closed = True

    @property
    def diagnostics(self) -> PlaybackDiagnostics:
        with self._lock:
            return PlaybackDiagnostics(
                output_underflows=self._underflows,
                first_output_dac_time_s=self._first_dac_time,
                frames_submitted=self._cursor,
                total_frames=self._sample_count,
                completed=self._cursor >= self._sample_count,
                callback_errors=tuple(self._errors),
            )


class PortAudioWindowsBackend:
    """Enumerate and stream Windows audio endpoints through PortAudio.

    sounddevice is imported lazily. Tests may inject a compatible fake
    module; normal construction is Windows-only.
    """

    def __init__(self, sounddevice_module: Any | None = None) -> None:
        if sounddevice_module is None:
            if platform.system() != "Windows":
                raise OSError("PortAudioWindowsBackend is available only on Windows 11")
            windows_version = sys.getwindowsversion()
            if windows_version.major != 10 or windows_version.build < 22_000:
                raise OSError("Awave PhaseAlign audio backend requires Windows 11 (build 22000 or newer)")
            try:
                import sounddevice as sd
            except ImportError as exc:
                raise AudioBackendError(
                    "Install the Windows audio extra: pip install awave-phasealign[audio]"
                ) from exc
            sounddevice_module = sd
        self._sd = sounddevice_module

    def list_devices(self) -> tuple[AudioDevice, ...]:
        try:
            host_apis = self._sd.query_hostapis()
            raw_devices = self._sd.query_devices()
        except Exception as exc:
            raise AudioBackendError(f"Windows audio endpoint enumeration failed: {exc}") from exc
        result = []
        for index, info in enumerate(raw_devices):
            host_index = int(info["hostapi"])
            host = host_apis[host_index]
            result.append(AudioDevice(
                device_index=index,
                host_api_index=host_index,
                name=str(info["name"]),
                host_api=str(host["name"]),
                max_input_channels=int(info["max_input_channels"]),
                max_output_channels=int(info["max_output_channels"]),
                default_sample_rate=float(info["default_samplerate"]),
                is_default_input=(
                    host.get("default_input_device") is not None
                    and int(host["default_input_device"]) == index
                ),
                is_default_output=(
                    host.get("default_output_device") is not None
                    and int(host["default_output_device"]) == index
                ),
            ))
        return tuple(result)

    def _resolve(self, device: AudioDevice) -> dict[str, Any]:
        """Resolve a descriptor against the latest PortAudio enumeration.

        A unique metadata match survives index changes. If multiple identical
        endpoints exist, retain the original index only while it still matches;
        otherwise fail closed rather than opening an arbitrary microphone.
        """
        try:
            raw_devices = self._sd.query_devices()
            host_apis = self._sd.query_hostapis()
        except Exception as exc:
            raise AudioBackendError("audio endpoint disappeared; refresh device list") from exc

        matches: list[tuple[int, dict[str, Any]]] = []
        for index, candidate in enumerate(raw_devices):
            try:
                host_index = int(candidate["hostapi"])
                host = host_apis[host_index]
                same_endpoint = (
                    str(candidate["name"]) == device.name
                    and str(host["name"]) == device.host_api
                    and int(candidate["max_input_channels"]) == device.max_input_channels
                    and int(candidate["max_output_channels"]) == device.max_output_channels
                    and math.isclose(
                        float(candidate["default_samplerate"]),
                        device.default_sample_rate,
                        rel_tol=0.0,
                        abs_tol=0.1,
                    )
                )
            except (IndexError, KeyError, TypeError, ValueError):
                same_endpoint = False
            if same_endpoint:
                matches.append((index, candidate))

        if not matches:
            raise AudioBackendError(
                "audio endpoint is no longer available; refresh the device list and select it again"
            )
        if len(matches) == 1:
            resolved_index, info = matches[0]
        else:
            original = next(
                ((index, info) for index, info in matches if index == device.device_index),
                None,
            )
            if original is None:
                raise AudioBackendError(
                    "multiple indistinguishable endpoints were found; refresh and select the endpoint again"
                )
            resolved_index, info = original

        resolved = dict(info)
        resolved["_awave_resolved_index"] = resolved_index
        return resolved

    @staticmethod
    def _resolved_index(info: dict[str, Any]) -> int:
        return int(info["_awave_resolved_index"])

    def _extra_settings(self, device: AudioDevice, exclusive: bool) -> Any:
        if _is_wasapi(device.host_api):
            return self._sd.WasapiSettings(
                exclusive=exclusive,
                auto_convert=False,
                explicit_sample_format=False,
            )
        if exclusive:
            raise ValueError("exclusive mode is only available for WASAPI endpoints")
        return None

    def _probe(
        self, device: AudioDevice, *, input_direction: bool,
        sample_rates: tuple[int, ...] | None,
    ) -> tuple[AudioFormat, ...]:
        info = self._resolve(device)
        maximum = int(info["max_input_channels" if input_direction else "max_output_channels"])
        if maximum < 1:
            return ()
        rates = sample_rates or DEFAULT_SAMPLE_RATES
        formats: list[AudioFormat] = []
        modes = (False, True) if _is_wasapi(device.host_api) else (False,)
        check = (
            self._sd.check_input_settings if input_direction
            else self._sd.check_output_settings
        )
        for exclusive in modes:
            extra = self._extra_settings(device, exclusive)
            for rate in rates:
                if isinstance(rate, bool) or not isinstance(rate, int) or rate < 8_000:
                    continue
                for channels in range(1, maximum + 1):
                    dtypes = ("float32", "int32", "int16") if input_direction else ("float32",)
                    for dtype in dtypes:
                        try:
                            check(
                                device=self._resolved_index(info),
                                channels=channels,
                                dtype=dtype,
                                samplerate=rate,
                                extra_settings=extra,
                            )
                        except Exception:
                            continue
                        formats.append(AudioFormat(
                            sample_rate=rate, channels=channels,
                            dtype=dtype, exclusive=exclusive,
                        ))
        return tuple(formats)

    def probe_input_formats(
        self, device: AudioDevice, *, sample_rates: tuple[int, ...] | None = None,
    ) -> tuple[AudioFormat, ...]:
        return self._probe(device, input_direction=True, sample_rates=sample_rates)

    def probe_output_formats(
        self, device: AudioDevice, *, sample_rates: tuple[int, ...] | None = None,
    ) -> tuple[AudioFormat, ...]:
        return self._probe(device, input_direction=False, sample_rates=sample_rates)

    def open_input(
        self, device: AudioDevice, audio_format: AudioFormat, *,
        queue_blocks: int = 256,
    ) -> _CaptureSession:
        info = self._resolve(device)
        audio_format.validate(max_channels=int(info["max_input_channels"]))
        if isinstance(queue_blocks, bool) or not isinstance(queue_blocks, int) or queue_blocks < 2:
            raise ValueError("queue_blocks must be an integer >= 2")
        extra = self._extra_settings(device, audio_format.exclusive)
        try:
            self._sd.check_input_settings(
                device=self._resolved_index(info), channels=audio_format.channels,
                dtype=audio_format.dtype, samplerate=audio_format.sample_rate,
                extra_settings=extra,
            )
            holder: dict[str, _CaptureSession] = {}
            def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                holder["session"].callback(indata, frames, time_info, status)
            stream = self._sd.InputStream(
                device=self._resolved_index(info), channels=audio_format.channels,
                samplerate=audio_format.sample_rate, dtype=audio_format.dtype,
                blocksize=0, latency="high", extra_settings=extra, callback=callback,
            )
            session = _CaptureSession(self._sd, stream, queue_blocks=queue_blocks)
            holder["session"] = session
            return session
        except Exception as exc:
            raise AudioBackendError(f"could not open input endpoint: {exc}") from exc

    def open_output(
        self, device: AudioDevice, audio_format: AudioFormat, samples: np.ndarray,
    ) -> _PlaybackSession:
        info = self._resolve(device)
        audio_format.validate(
            max_channels=int(info["max_output_channels"]), allow_integer=False,
        )
        signal = np.asarray(samples, dtype=np.float32)
        if signal.ndim != 2 or signal.shape[1] != audio_format.channels or signal.shape[0] == 0:
            raise ValueError("playback samples must be non-empty [frames, channels] data")
        if not np.all(np.isfinite(signal)) or float(np.max(np.abs(signal))) > 1.0:
            raise ValueError("playback signal must be finite and within [-1, 1]")
        signal = np.array(signal, dtype=np.float32, order="C", copy=True)
        signal.setflags(write=False)
        extra = self._extra_settings(device, audio_format.exclusive)
        try:
            self._sd.check_output_settings(
                device=self._resolved_index(info), channels=audio_format.channels,
                dtype=audio_format.dtype, samplerate=audio_format.sample_rate,
                extra_settings=extra,
            )
            holder: dict[str, _PlaybackSession] = {}
            def callback(outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                holder["session"].callback(outdata, frames, time_info, status)
            stream = self._sd.OutputStream(
                device=self._resolved_index(info), channels=audio_format.channels,
                samplerate=audio_format.sample_rate, dtype=audio_format.dtype,
                blocksize=0, latency="high", extra_settings=extra, callback=callback,
            )
            session = _PlaybackSession(self._sd, stream, len(signal))
            session.attach_samples(signal)
            holder["session"] = session
            return session
        except Exception as exc:
            raise AudioBackendError(f"could not open output endpoint: {exc}") from exc
