import numpy as np
import pytest

from awave_phasealign.audio_backend import (
    AudioBlock, CaptureDiagnostics, PlaybackDiagnostics,
)
from awave_phasealign.stream_monitor import (
    CaptureStreamMonitor, StreamMonitorConfig,
)


def _block(adc_time, callback_time, samples=None, *, overflow=False):
    if samples is None:
        samples = np.full((4, 1), 0.1, dtype=np.float32)
    return AudioBlock(
        samples=np.asarray(samples, dtype=np.float32),
        adc_time_s=adc_time,
        callback_time_s=callback_time,
        input_overflow=overflow,
        status_text="",
    )


def _capture(**kwargs):
    return CaptureDiagnostics(
        callback_input_overflows=kwargs.get("overflows", 0),
        dropped_blocks=kwargs.get("dropped", 0),
        callback_errors=kwargs.get("errors", ()),
    )


def _playback(**kwargs):
    return PlaybackDiagnostics(
        output_underflows=kwargs.get("underflows", 0),
        first_output_dac_time_s=1.0,
        frames_submitted=kwargs.get("frames", 8),
        total_frames=kwargs.get("total", 8),
        completed=kwargs.get("completed", True),
        callback_errors=kwargs.get("errors", ()),
    )


def test_accepts_contiguous_capture_with_complete_playback():
    monitor = CaptureStreamMonitor(StreamMonitorConfig(
        sample_rate=48_000, expected_frames=8,
        max_timestamp_error_samples=0.1,
    ))
    monitor.add_block(_block(1.0, 2.0))
    monitor.add_block(_block(1.0 + 4 / 48_000, 2.0001))
    report = monitor.finalize(_capture(), _playback())
    assert report.accepted
    assert report.block_count == 2
    assert report.total_frames == 8
    assert report.duration_s == pytest.approx(8 / 48_000)
    assert report.max_timestamp_error_samples == pytest.approx(0.0, abs=1e-8)
    assert report.playback_completed


def test_rejects_adc_timestamp_gap_even_when_all_blocks_arrived():
    monitor = CaptureStreamMonitor(StreamMonitorConfig(
        sample_rate=48_000, max_timestamp_error_samples=1.0,
    ))
    monitor.add_block(_block(1.0, 2.0))
    monitor.add_block(_block(1.0 + 6 / 48_000, 2.0001))
    report = monitor.finalize(_capture())
    assert not report.accepted
    assert any("ADC timestamp discontinuity" in reason for reason in report.reasons)
    assert report.max_timestamp_error_samples == pytest.approx(2.0)


def test_callback_gap_is_diagnostic_and_only_gates_when_configured():
    monitor = CaptureStreamMonitor(StreamMonitorConfig(
        sample_rate=48_000, max_callback_gap_s=0.01,
    ))
    monitor.add_block(_block(1.0, 2.0))
    monitor.add_block(_block(1.0 + 4 / 48_000, 2.1))
    report = monitor.finalize(_capture())
    assert not report.accepted
    assert report.max_callback_gap_s == pytest.approx(0.1)


def test_rejects_clipping_and_nonfinite_samples():
    monitor = CaptureStreamMonitor(StreamMonitorConfig(sample_rate=48_000))
    monitor.add_block(_block(1.0, 2.0, np.array([[0.1], [1.0], [np.nan], [0.2]], dtype=np.float32)))
    report = monitor.finalize(_capture())
    assert not report.accepted
    assert report.clipping_fraction == pytest.approx(1 / 3)
    assert report.nonfinite_sample_count == 1
    assert any("non-finite" in reason for reason in report.reasons)
    assert any("clipping" in reason for reason in report.reasons)


def test_rejects_backend_overflows_dropped_blocks_and_playback_underflow():
    monitor = CaptureStreamMonitor(StreamMonitorConfig(sample_rate=48_000))
    monitor.add_block(_block(1.0, 2.0, overflow=True))
    report = monitor.finalize(
        _capture(overflows=1, dropped=2),
        _playback(underflows=1, completed=False, frames=4),
    )
    assert not report.accepted
    assert report.input_overflows == 1
    assert report.dropped_blocks == 2
    assert report.output_underflows == 1
    assert not report.playback_completed
    assert any("input overflow" in reason for reason in report.reasons)
    assert any("queue dropped" in reason for reason in report.reasons)
    assert any("output underflow" in reason for reason in report.reasons)
    assert any("complete excitation" in reason for reason in report.reasons)


def test_rejects_wrong_capture_length_and_channel_count_change():
    monitor = CaptureStreamMonitor(StreamMonitorConfig(
        sample_rate=48_000, expected_frames=12,
    ))
    monitor.add_block(_block(1.0, 2.0))
    monitor.add_block(_block(
        1.0 + 4 / 48_000, 2.0001, np.zeros((4, 2), dtype=np.float32)
    ))
    report = monitor.finalize(_capture())
    assert not report.accepted
    assert report.total_frames == 8
    assert any("channel count changed" in reason for reason in report.reasons)
    assert any("frame count differs" in reason for reason in report.reasons)


def test_monitor_cannot_be_reused_after_finalization():
    monitor = CaptureStreamMonitor(StreamMonitorConfig(sample_rate=48_000))
    monitor.add_block(_block(1.0, 2.0))
    monitor.finalize(_capture())
    with pytest.raises(RuntimeError):
        monitor.add_block(_block(1.0, 2.0))
    with pytest.raises(RuntimeError):
        monitor.finalize(_capture())


@pytest.mark.parametrize("kwargs", [
    {"sample_rate": True},
    {"sample_rate": 48_000, "expected_frames": True},
    {"sample_rate": 48_000, "max_timestamp_error_samples": True},
    {"sample_rate": 48_000, "clipping_threshold": 0.0},
    {"sample_rate": 48_000, "max_clipping_fraction": 1.1},
    {"sample_rate": 48_000, "max_callback_gap_s": 0.0},
])
def test_monitor_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        CaptureStreamMonitor(StreamMonitorConfig(**kwargs))



def test_rejects_playback_without_a_valid_dac_timestamp():
    monitor = CaptureStreamMonitor(StreamMonitorConfig(sample_rate=48_000))
    monitor.add_block(_block(1.0, 2.0))
    playback = PlaybackDiagnostics(
        output_underflows=0,
        first_output_dac_time_s=None,
        frames_submitted=4,
        total_frames=4,
        completed=True,
        callback_errors=(),
    )
    report = monitor.finalize(_capture(), playback)
    assert not report.accepted
    assert any("DAC timestamp" in reason for reason in report.reasons)



def test_rejects_all_zero_capture():
    monitor = CaptureStreamMonitor(StreamMonitorConfig(sample_rate=48_000))
    monitor.add_block(_block(1.0, 2.0, np.zeros((4, 1), dtype=np.float32)))
    report = monitor.finalize(_capture())
    assert not report.accepted
    assert any("no measurable digital signal" in reason for reason in report.reasons)


def test_monitor_rejects_boolean_callback_gap_threshold():
    with pytest.raises(ValueError):
        CaptureStreamMonitor(StreamMonitorConfig(
            sample_rate=48_000, max_callback_gap_s=True,
        ))
