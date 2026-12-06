import json
from pathlib import Path

import pytest

from awave_phasealign.session_logging import SessionLogger


def test_session_logger_writes_structured_events_and_closes(tmp_path):
    logger = SessionLogger.start(tmp_path)
    log_path = logger.path
    logger.event("device_selected", input_rate=48000, channels=1, names=["USB mic"])
    logger.close(status="completed")

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [item["event"] for item in records] == [
        "session_started", "device_selected", "session_ended"
    ]
    assert all(item["schema_version"] == 1 for item in records)
    assert [item["sequence"] for item in records] == list(range(1, len(records) + 1))
    assert records[1]["details"]["input_rate"] == 48000
    assert records[-1]["details"]["status"] == "completed"
    with pytest.raises(RuntimeError, match="closed"):
        logger.event("late_event")


def test_session_logger_records_exception_traceback(tmp_path):
    logger = SessionLogger.start(tmp_path)
    try:
        raise ValueError("synthetic capture failure")
    except ValueError as exc:
        logger.exception("capture_failed", exc, stage_id="route-cdt")
    logger.close()

    records = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    failure = records[1]
    assert failure["event"] == "capture_failed"
    assert failure["details"]["exception_type"] == "ValueError"
    assert "synthetic capture failure" in failure["details"]["traceback"]
    assert failure["details"]["stage_id"] == "route-cdt"


def test_session_logger_requires_existing_user_selected_writable_directory(tmp_path):
    with pytest.raises(ValueError, match="must already exist"):
        SessionLogger.start(tmp_path / "missing")
    with pytest.raises(TypeError, match="filesystem path"):
        SessionLogger.start(None)


def test_session_logger_context_manager_marks_failed_session(tmp_path):
    with pytest.raises(RuntimeError, match="boom"):
        with SessionLogger.start(tmp_path) as logger:
            logger.event("measurement_started")
            raise RuntimeError("boom")
    records = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    assert records[-2]["event"] == "unhandled_session_exception"
    assert records[-1]["details"]["status"] == "failed"


def test_logged_operation_records_start_completion_and_failure(tmp_path):
    from awave_phasealign.session_logging import logged_operation

    logger = SessionLogger.start(tmp_path)

    @logged_operation("synthetic_operation")
    def succeeds(*, session_logger=None):
        return 42

    @logged_operation("synthetic_failure")
    def fails(*, session_logger=None):
        raise LookupError("operation failure")

    assert succeeds(session_logger=logger) == 42
    with pytest.raises(LookupError, match="operation failure"):
        fails(session_logger=logger)
    logger.close()
    records = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    names = [(item["event"], item["details"].get("operation")) for item in records]
    assert ("operation_started", "synthetic_operation") in names
    assert ("operation_completed", "synthetic_operation") in names
    assert ("operation_failed", "synthetic_failure") in names


def test_session_logger_closes_file_even_if_final_flush_fails(tmp_path, monkeypatch):
    logger = SessionLogger.start(tmp_path)
    stream = logger._stream

    def fail_final_event(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(logger, "event", fail_final_event)
    with pytest.raises(OSError, match="disk full"):
        logger.close()
    assert stream.closed
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="closed"):
        logger.event("after_close")


def test_session_logger_serializes_concurrent_events_without_corrupting_jsonl(tmp_path):
    import threading

    logger = SessionLogger.start(tmp_path)
    worker_count = 8
    events_per_worker = 25
    barrier = threading.Barrier(worker_count)

    def write_events(worker):
        barrier.wait()
        for sequence in range(events_per_worker):
            logger.event("concurrent_event", worker=worker, sequence=sequence)

    threads = [threading.Thread(target=write_events, args=(worker,))
               for worker in range(worker_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    logger.close()

    records = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    assert [item["sequence"] for item in records] == list(range(1, len(records) + 1))
    concurrent = [item for item in records if item["event"] == "concurrent_event"]
    assert len(concurrent) == worker_count * events_per_worker
    assert len({(item["details"]["worker"], item["details"]["sequence"])
                for item in concurrent}) == worker_count * events_per_worker


def test_session_logger_sanitizes_nonfinite_values_and_arbitrary_objects(tmp_path):
    logger = SessionLogger.start(tmp_path)

    class SecretObject:
        def __repr__(self):
            raise AssertionError("repr must never be called")

    logger.event("safe_values", values=[float("nan"), float("inf"), SecretObject()])
    logger.close()
    records = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    values = records[1]["details"]["values"]
    assert values == ["nan", "inf", "<SecretObject>"]


def test_context_manager_closes_stream_if_exception_logging_fails(tmp_path, monkeypatch):
    logger = SessionLogger.start(tmp_path)
    stream = logger._stream

    def fail_exception(*args, **kwargs):
        raise OSError("exception log write failed")

    monkeypatch.setattr(logger, "exception", fail_exception)
    with pytest.raises(OSError, match="exception log write failed"):
        with logger:
            raise RuntimeError("original application error")
    assert stream.closed


def test_session_logger_closes_partial_file_if_startup_header_cannot_be_synced(tmp_path, monkeypatch):
    from pathlib import Path
    import awave_phasealign.session_logging as logging_module

    opened = []
    original_open = Path.open

    def tracking_open(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        opened.append(stream)
        return stream

    def fail_sync(_fd):
        raise OSError("sync failed")

    monkeypatch.setattr(Path, "open", tracking_open)
    monkeypatch.setattr(logging_module.os, "fsync", fail_sync)
    with pytest.raises(OSError, match="sync failed"):
        SessionLogger.start(tmp_path)
    assert len(opened) == 1
    assert opened[0].closed
