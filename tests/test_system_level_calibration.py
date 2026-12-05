import pytest

from awave_phasealign.level_calibration import LevelProbeReport
from awave_phasealign.system_level_calibration import (
    EmitterLevelTarget, calibrate_system_levels,
)


def _report(level, peak=-18.0, snr=30.0, clipping=0.0, stable=True):
    return LevelProbeReport(
        playback_level_dbfs=level,
        captured_peak_dbfs=peak,
        signal_rms_dbfs=peak - 9.0,
        noise_rms_dbfs=peak - 9.0 - snr,
        snr_db=snr,
        clipping_fraction=clipping,
        stable=stable,
    )


def _target(emitter_id, channels, *, confirmed=True):
    return EmitterLevelTarget(
        emitter_id=emitter_id,
        channels=channels,
        context_fingerprint=f"usb-mic|dac|48k|{emitter_id}",
        routing_confirmed=confirmed,
    )


def test_system_calibrates_reference_marker_once_and_each_physical_emitter_separately():
    marker_calls = []
    sweep_calls = []
    emitters = [
        _target("cdt-left", (1,)),
        _target("cdt-right", (2,)),
        _target("r6-left", (3,)),
        _target("r6-right", (4,)),
        _target("tonemix-left", (5,)),
        _target("tonemix-right", (6,)),
        _target("subwoofer", (7, 8)),
    ]

    def marker_probe(level):
        marker_calls.append(level)
        return _report(level)

    def sweep_probe(target, level):
        sweep_calls.append((target.emitter_id, target.channels, level))
        return _report(level)

    result = calibrate_system_levels(
        marker_probe=marker_probe,
        sweep_probe=sweep_probe,
        marker_context_fingerprint="usb-mic|dac|48k|right-cdt-marker",
        marker_routing_confirmed=True,
        emitters=emitters,
    )
    assert result.accepted
    assert len(marker_calls) == 1
    assert len(result.sweep_results) == 7
    assert {emitter_id for emitter_id, _, _ in sweep_calls} == {
        "cdt-left", "cdt-right", "r6-left", "r6-right",
        "tonemix-left", "tonemix-right", "subwoofer",
    }
    assert result.sweep_for("subwoofer").accepted


def test_unconfirmed_marker_route_fails_closed_before_any_probe():
    calls = []
    targets = [_target("cdt-left", (1,))]
    result = calibrate_system_levels(
        marker_probe=lambda level: calls.append(("marker", level)) or _report(level),
        sweep_probe=lambda target, level: calls.append((target.emitter_id, level)) or _report(level),
        marker_context_fingerprint="marker-context",
        marker_routing_confirmed=False,
        emitters=targets,
    )
    assert not result.accepted
    assert calls == []
    assert result.marker is None
    assert "not confirmed" in result.reasons[0]


def test_any_unconfirmed_emitter_route_prevents_all_probes():
    calls = []
    targets = [_target("cdt-left", (1,)), _target("r6-left", (3,), confirmed=False)]
    result = calibrate_system_levels(
        marker_probe=lambda level: calls.append(("marker", level)) or _report(level),
        sweep_probe=lambda target, level: calls.append((target.emitter_id, level)) or _report(level),
        marker_context_fingerprint="marker-context",
        marker_routing_confirmed=True,
        emitters=targets,
    )
    assert not result.accepted
    assert calls == []
    assert "r6-left" in result.reasons[0]


def test_marker_failure_blocks_all_sweep_probes():
    calls = []
    result = calibrate_system_levels(
        marker_probe=lambda level: _report(level, stable=False),
        sweep_probe=lambda target, level: calls.append(target.emitter_id) or _report(level),
        marker_context_fingerprint="marker-context",
        marker_routing_confirmed=True,
        emitters=[_target("cdt-left", (1,))],
    )
    assert not result.accepted
    assert result.marker is not None and not result.marker.accepted
    assert calls == []


def test_sweep_failure_is_reported_for_the_specific_emitter():
    def sweep_probe(target, level):
        if target.emitter_id == "subwoofer":
            return _report(level, stable=False)
        return _report(level)
    result = calibrate_system_levels(
        marker_probe=_report,
        sweep_probe=sweep_probe,
        marker_context_fingerprint="marker-context",
        marker_routing_confirmed=True,
        emitters=[_target("cdt-left", (1,)), _target("subwoofer", (7, 8))],
    )
    assert not result.accepted
    assert result.sweep_for("cdt-left").accepted
    assert not result.sweep_for("subwoofer").accepted
    assert any("subwoofer" in reason for reason in result.reasons)


def test_duplicate_ids_and_channel_collisions_are_rejected():
    common = dict(
        marker_probe=_report,
        sweep_probe=lambda target, level: _report(level),
        marker_context_fingerprint="marker-context",
        marker_routing_confirmed=True,
    )
    with pytest.raises(ValueError, match="unique"):
        calibrate_system_levels(
            **common, emitters=[_target("same", (1,)), _target("same", (2,))]
        )
    with pytest.raises(ValueError, match="multiple emitters"):
        calibrate_system_levels(
            **common, emitters=[_target("left", (1,)), _target("right", (1,))]
        )


def test_linked_subwoofer_outputs_must_be_one_group():
    with pytest.raises(ValueError, match="one linked emitter"):
        calibrate_system_levels(
            marker_probe=_report,
            sweep_probe=lambda target, level: _report(level),
            marker_context_fingerprint="marker-context",
            marker_routing_confirmed=True,
            emitters=[_target("subwoofer", (7,))],
        )


def test_empty_emitters_and_empty_context_are_rejected():
    common = dict(
        marker_probe=_report,
        sweep_probe=lambda target, level: _report(level),
        marker_routing_confirmed=True,
    )
    with pytest.raises(ValueError):
        calibrate_system_levels(**common, marker_context_fingerprint="marker", emitters=[])
    with pytest.raises(ValueError):
        calibrate_system_levels(
            **common, marker_context_fingerprint=" ", emitters=[_target("cdt-left", (1,))]
        )


def test_each_emitter_uses_its_own_context_fingerprint():
    seen = []
    def sweep_probe(target, level):
        seen.append((target.emitter_id, target.context_fingerprint))
        return _report(level)
    result = calibrate_system_levels(
        marker_probe=_report,
        sweep_probe=sweep_probe,
        marker_context_fingerprint="marker-context",
        marker_routing_confirmed=True,
        emitters=[_target("cdt-left", (1,)), _target("r6-right", (4,))],
    )
    assert result.accepted
    assert seen == [
        ("cdt-left", "usb-mic|dac|48k|cdt-left"),
        ("r6-right", "usb-mic|dac|48k|r6-right"),
    ]


def test_target_rejects_invalid_channel_metadata():
    with pytest.raises(ValueError):
        _target("bad", (0,)).validate()
    with pytest.raises(ValueError):
        _target("bad", (2, 1)).validate()
    with pytest.raises(ValueError):
        _target("bad", (7, 8,)).validate()
