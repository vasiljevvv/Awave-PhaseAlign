import pytest

from awave_phasealign.level_calibration import LevelProbeReport
from awave_phasealign.summation_context import SummationMeasurementContext
from awave_phasealign.system_level_calibration import (
    EmitterLevelTarget, calibrate_system_levels,
)


def _context(marker_reference="marker-context", marker_level=-36.0):
    return SummationMeasurementContext(
        system_context_fingerprint="system-v1",
        microphone_position_fingerprint="mic-v1",
        reference_path_fingerprint="right-cdt-v1",
        timebase_reference_fingerprint="dual-marker-v1",
        dsp_state_fingerprint="dsp-v1",
        playback_level_reference_fingerprint=marker_reference,
        playback_level_dbfs=marker_level,
        signal_chain_fingerprint="signal-chain-v1",
        frequency_grid_fingerprint="grid-v1",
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


def _target(emitter_id, channels):
    return EmitterLevelTarget(
        emitter_id=emitter_id,
        channels=channels,
        context_fingerprint=f"usb-mic|dac|48k|{emitter_id}",
    )


def _confirm_all(target):
    return True


def test_system_calibrates_reference_marker_once_and_each_physical_emitter_separately():
    calls = []
    emitters = [
        _target("cdt-left", (1,)), _target("cdt-right", (2,)),
        _target("r6-left", (3,)), _target("r6-right", (4,)),
        _target("tonemix-left", (5,)), _target("tonemix-right", (6,)),
        _target("subwoofer", (7, 8)),
    ]

    def marker_probe(level):
        calls.append(("marker_probe", level))
        return _report(level)

    def confirm_sweep(target):
        calls.append(("confirm", target.emitter_id))
        return True

    def sweep_probe(target, level):
        calls.append(("sweep_probe", target.emitter_id, target.channels, level))
        return _report(level)

    result = calibrate_system_levels(
        marker_probe=marker_probe,
        sweep_probe=sweep_probe,
        confirm_marker_routing=lambda: calls.append(("confirm_marker",)) or True,
        confirm_sweep_routing=confirm_sweep,
        marker_context_fingerprint="usb-mic|dac|48k|right-cdt-marker",
        summation_context=_context("usb-mic|dac|48k|right-cdt-marker"),
        emitters=emitters,
    )
    assert result.accepted
    assert calls.count(("confirm_marker",)) == 1
    assert sum(1 for c in calls if c[0] == "marker_probe") == 1
    assert len(result.sweep_results) == 7
    assert {c[1] for c in calls if c[0] == "sweep_probe"} == {
        "cdt-left", "cdt-right", "r6-left", "r6-right",
        "tonemix-left", "tonemix-right", "subwoofer",
    }
    assert result.sweep_for("subwoofer").accepted
    assert calls.index(("confirm", "cdt-left")) < calls.index(("sweep_probe", "cdt-left", (1,), -36.0))


def test_unconfirmed_marker_route_fails_closed_before_any_probe():
    calls = []
    result = calibrate_system_levels(
        marker_probe=lambda level: calls.append(("marker", level)) or _report(level),
        sweep_probe=lambda target, level: calls.append((target.emitter_id, level)) or _report(level),
        confirm_marker_routing=lambda: False,
        confirm_sweep_routing=_confirm_all,
        marker_context_fingerprint="marker-context",
        summation_context=_context(),
        emitters=[_target("cdt-left", (1,))],
    )
    assert not result.accepted
    assert calls == []
    assert result.marker is None
    assert "not confirmed" in result.reasons[0]


def test_unconfirmed_emitter_stops_before_its_probe_and_remaining_emitters():
    calls = []
    targets = [_target("cdt-left", (1,)), _target("r6-left", (3,)), _target("subwoofer", (7, 8))]
    def confirm(target):
        calls.append(("confirm", target.emitter_id))
        return target.emitter_id == "cdt-left"
    result = calibrate_system_levels(
        marker_probe=lambda level: calls.append(("marker", level)) or _report(level),
        sweep_probe=lambda target, level: calls.append(("sweep", target.emitter_id)) or _report(level),
        confirm_marker_routing=lambda: True,
        confirm_sweep_routing=confirm,
        marker_context_fingerprint="marker-context",
        summation_context=_context(),
        emitters=targets,
    )
    assert not result.accepted
    assert ("sweep", "cdt-left") in calls
    assert ("confirm", "r6-left") in calls
    assert ("sweep", "r6-left") not in calls
    assert ("confirm", "subwoofer") not in calls
    assert any("r6-left" in reason for reason in result.reasons)


def test_marker_failure_blocks_all_sweep_probes_and_routing_prompts():
    calls = []
    result = calibrate_system_levels(
        marker_probe=lambda level: _report(level, stable=False),
        sweep_probe=lambda target, level: calls.append(target.emitter_id) or _report(level),
        confirm_marker_routing=lambda: True,
        confirm_sweep_routing=lambda target: (calls.append(("confirm", target.emitter_id)) or True),
        marker_context_fingerprint="marker-context",
        summation_context=_context(),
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
        confirm_marker_routing=lambda: True,
        confirm_sweep_routing=_confirm_all,
        marker_context_fingerprint="marker-context",
        summation_context=_context(),
        emitters=[_target("cdt-left", (1,)), _target("subwoofer", (7, 8))],
    )
    assert not result.accepted
    assert result.sweep_for("cdt-left").accepted
    assert not result.sweep_for("subwoofer").accepted
    assert any("subwoofer" in reason for reason in result.reasons)


def test_duplicate_ids_and_channel_collisions_are_rejected():
    common = dict(
        marker_probe=_report, sweep_probe=lambda target, level: _report(level),
        confirm_marker_routing=lambda: True, confirm_sweep_routing=_confirm_all,
        marker_context_fingerprint="marker-context",
        summation_context=_context(),
    )
    with pytest.raises(ValueError, match="unique"):
        calibrate_system_levels(**common, emitters=[_target("same", (1,)), _target("same", (2,))])
    with pytest.raises(ValueError, match="multiple emitters"):
        calibrate_system_levels(**common, emitters=[_target("left", (1,)), _target("right", (1,))])


def test_linked_subwoofer_outputs_must_be_one_group():
    with pytest.raises(ValueError, match="physical output channel"):
        calibrate_system_levels(
            marker_probe=_report, sweep_probe=lambda target, level: _report(level),
            confirm_marker_routing=lambda: True, confirm_sweep_routing=_confirm_all,
            marker_context_fingerprint="marker-context", summation_context=_context(),
            emitters=[_target("subwoofer", (8,))],
        )


def test_empty_emitters_and_empty_context_are_rejected():
    common = dict(
        marker_probe=_report, sweep_probe=lambda target, level: _report(level),
        confirm_marker_routing=lambda: True, confirm_sweep_routing=_confirm_all,
    )
    with pytest.raises(ValueError):
        calibrate_system_levels(**common, marker_context_fingerprint="marker", summation_context=_context("marker"), emitters=[])
    with pytest.raises(ValueError):
        calibrate_system_levels(**common, marker_context_fingerprint=" ", summation_context=_context(), emitters=[_target("cdt-left", (1,))])


def test_each_emitter_uses_its_own_context_fingerprint():
    seen = []
    def sweep_probe(target, level):
        seen.append((target.emitter_id, target.context_fingerprint))
        return _report(level)
    result = calibrate_system_levels(
        marker_probe=_report, sweep_probe=sweep_probe,
        confirm_marker_routing=lambda: True, confirm_sweep_routing=_confirm_all,
        marker_context_fingerprint="marker-context",
        summation_context=_context(),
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
    with pytest.raises(ValueError, match="physical output channel"):
        _target("bad", (8,)).validate()


def test_routing_confirmation_callback_must_return_boolean():
    with pytest.raises(ValueError, match="return boolean"):
        calibrate_system_levels(
            marker_probe=_report, sweep_probe=lambda target, level: _report(level),
            confirm_marker_routing=lambda: 1, confirm_sweep_routing=_confirm_all,
            marker_context_fingerprint="marker-context", summation_context=_context(), emitters=[_target("cdt-left", (1,))],
        )



def test_distinct_speakers_cannot_be_misdeclared_as_one_multi_channel_emitter():
    with pytest.raises(ValueError, match="physical output channel"):
        _target("both-cdt", (1, 2)).validate()
    with pytest.raises(ValueError, match="physical output channel"):
        _target("midbass-pair", (3, 4)).validate()


def test_marker_level_must_match_shared_summation_context():
    result = calibrate_system_levels(
        marker_probe=_report,
        sweep_probe=lambda target, level: _report(level),
        confirm_marker_routing=lambda: True,
        confirm_sweep_routing=_confirm_all,
        marker_context_fingerprint="marker-context",
        summation_context=_context(marker_level=-30.0),
        emitters=[_target("cdt-left", (1,))],
    )
    assert not result.accepted
    assert result.marker is not None and result.marker.accepted
    assert not result.sweep_results
    assert "differs from shared summation context" in result.reasons[0]


def test_marker_calibration_reference_identity_must_match_shared_context():
    with pytest.raises(ValueError, match="playback-level reference fingerprint"):
        calibrate_system_levels(
            marker_probe=_report,
            sweep_probe=lambda target, level: _report(level),
            confirm_marker_routing=lambda: True,
            confirm_sweep_routing=_confirm_all,
            marker_context_fingerprint="wrong-marker-context",
            summation_context=_context(),
            emitters=[_target("cdt-left", (1,))],
        )