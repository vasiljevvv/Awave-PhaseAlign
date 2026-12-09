"""Evidence-bound creation of individual Awave A10D measurement sessions.

This module does not invent microphone calibration, DSP state, routing
acknowledgements or measurement context. It assembles a session only from
currently selected audio endpoints and explicitly supplied, validated
measurement evidence.
"""
from __future__ import annotations

import hashlib
import json

from .a10d_dsp_state import A10DDSPState
from .acoustic_crossover import AcousticCrossoverConfig, AcousticFilter
from .audio_backend import AudioDevice, AudioFormat
from .global_optimizer import A10D_EMITTER_CHANNEL_GROUPS
from .guided_workflow import GuidedWorkflow
from .project_autosave import A10DProjectAutosave
from .session import MeasurementSession
from .summation_context import SummationMeasurementContext
from .microphone_calibration import MicrophoneCalibration


_EMITTER_SWEEP_CHANNELS = ("left", "right", "left", "left", "left", "left", "left")
_EMITTER_IDS = (
    "a10d_emitter_0", "a10d_emitter_1", "a10d_emitter_2",
    "a10d_emitter_3", "a10d_emitter_4", "a10d_emitter_5",
    "a10d_emitter_6",
)


class SessionPreparationError(ValueError):
    """Required, current evidence is missing or internally inconsistent."""


def confirmed_acoustic_crossover_from_workflow(
    workflow: GuidedWorkflow, emitter_index: int,
) -> AcousticCrossoverConfig:
    """Restore one emitter's acoustic HPF/LPF from the confirmed project baseline."""
    if not isinstance(workflow, GuidedWorkflow):
        raise TypeError("workflow must be a GuidedWorkflow")
    if type(emitter_index) is not int or not 0 <= emitter_index < 7:
        raise ValueError("emitter_index must be an integer from 0 through 6")
    try:
        workflow.require_stage_confirmation("record-acoustic-crossover-baseline")
    except (RuntimeError, ValueError) as exc:
        raise SessionPreparationError(
            "confirm the seven-emitter acoustic crossover baseline before preparing a session"
        ) from exc
    stage = next(
        (item for item in workflow.stages
         if item.stage_id == "record-acoustic-crossover-baseline"),
        None,
    )
    if stage is None:
        raise SessionPreparationError("project is missing its acoustic crossover baseline stage")
    action = next((item for item in stage.actions if item.key == "acoustic_crossover.baseline"), None)
    if action is None:
        raise SessionPreparationError("project is missing its acoustic crossover baseline record")
    try:
        baseline = json.loads(action.desired_value)
        row = baseline[emitter_index]
        if row.get("emitter_index") != emitter_index:
            raise ValueError("emitter index mismatch")
        def parse_filter(value):
            if value == "OFF":
                return None
            if not isinstance(value, dict):
                raise ValueError("filter descriptor must be OFF or an object")
            return AcousticFilter(
                float(value["frequency_hz"]),
                str(value["filter_type"]),
                float(value["slope_db_oct"]),
            )
        return AcousticCrossoverConfig(
            hpf=parse_filter(row["hpf"]),
            lpf=parse_filter(row["lpf"]),
        )
    except (TypeError, ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
        raise SessionPreparationError(
            "confirmed acoustic crossover baseline is malformed; recreate or repair the project baseline"
        ) from exc


def _digest(payload: dict) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _format_payload(value: AudioFormat) -> dict:
    return {
        "sample_rate": value.sample_rate,
        "channels": value.channels,
        "dtype": value.dtype,
        "exclusive": value.exclusive,
    }


def _filter_payload(value):
    if value is None:
        return "OFF"
    return {
        "frequency_hz": float(value.frequency_hz),
        "filter_type": value.filter_type.strip(),
        "slope_db_oct": float(value.slope_db_oct),
    }


def _require_acoustic_baseline(
    workflow: GuidedWorkflow, emitter_index: int,
    acoustic_crossover: AcousticCrossoverConfig,
) -> None:
    try:
        workflow.require_stage_confirmation("record-acoustic-crossover-baseline")
    except (RuntimeError, ValueError) as exc:
        raise SessionPreparationError(
            "confirm the acoustic crossover baseline before preparing measurement sessions"
        ) from exc
    stage = next(
        item for item in workflow.stages
        if item.stage_id == "record-acoustic-crossover-baseline"
    )
    action = next(
        item for item in stage.actions
        if item.key == "acoustic_crossover.baseline"
    )
    try:
        baseline = json.loads(action.desired_value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise SessionPreparationError(
            "saved acoustic crossover baseline is invalid"
        ) from exc
    if not isinstance(baseline, list) or len(baseline) != 7:
        raise SessionPreparationError(
            "project does not contain the complete seven-emitter acoustic baseline"
        )
    expected = {
        "emitter_index": emitter_index,
        "emitter": baseline[emitter_index].get("emitter"),
        "hpf": _filter_payload(acoustic_crossover.hpf),
        "lpf": _filter_payload(acoustic_crossover.lpf),
    }
    if baseline[emitter_index] != expected:
        raise SessionPreparationError(
            "provided acoustic HPF/LPF does not match the confirmed project baseline"
        )


def _confirmed_route(
    workflow: GuidedWorkflow, emitter_index: int,
) -> tuple[str, str]:
    stage_id = f"route-individual-emitter-{emitter_index}"
    try:
        workflow.require_stage_confirmation(stage_id)
    except (RuntimeError, ValueError) as exc:
        raise SessionPreparationError(
            f"confirm the individual DSP route stage; confirmation is missing or stale: {stage_id}"
        ) from exc
    stage = next((item for item in workflow.stages if item.stage_id == stage_id), None)
    if stage is None:
        raise SessionPreparationError(f"project is missing routing stage {stage_id}")
    snapshot = workflow.confirmed_snapshot.as_dict()
    for action in stage.actions:
        if snapshot.get(action.key, object()) != action.desired_value:
            raise SessionPreparationError(
                f"confirmed routing value changed: {action.key}"
            )
    route_values = {
        action.key: action.desired_value
        for action in stage.actions
    }
    expected_input = _EMITTER_SWEEP_CHANNELS[emitter_index]
    if route_values.get("routing.playback_input") != expected_input:
        raise SessionPreparationError(
            "confirmed routing input does not match this emitter's sweep channel"
        )
    if route_values.get("routing.reference_marker") != "right_input_to_output_2":
        raise SessionPreparationError(
            "right-CDT acoustic reference path is not confirmed"
        )
    for channel in range(1, 9):
        key = f"routing.output_{channel}.enabled"
        if key not in route_values or type(route_values[key]) is not bool:
            raise SessionPreparationError(
                f"confirmed route is missing the output state for CH{channel}"
            )
    required_outputs = set(A10D_EMITTER_CHANNEL_GROUPS[emitter_index]) | {2}
    for channel in range(1, 9):
        if route_values[f"routing.output_{channel}.enabled"] != (
            channel in required_outputs
        ):
            raise SessionPreparationError(
                f"confirmed route does not match the expected active output set for CH{channel}"
            )
    routing_fingerprint = _digest({
        "stage_id": stage_id,
        "values": sorted(route_values.items()),
    })
    return stage_id, routing_fingerprint


def prepare_a10d_emitter_session(
    workflow: GuidedWorkflow,
    emitter_index: int,
    *,
    current_dsp_state: A10DDSPState,
    summation_context: SummationMeasurementContext,
    acoustic_crossover: AcousticCrossoverConfig,
    input_device: AudioDevice,
    output_device: AudioDevice,
    input_format: AudioFormat,
    output_format: AudioFormat,
    input_channel: int,
    microphone_calibration: MicrophoneCalibration,
    required_repeats: int = 3,
    session_logger=None,
) -> MeasurementSession:
    """Create one session only when its routing and acquisition evidence agree.

    The typed calibration must be parsed from the selected source file. Its
    exact source hash, orientation and fingerprint are bound to this session.
    """
    if not isinstance(workflow, GuidedWorkflow):
        raise TypeError("workflow must be a GuidedWorkflow")
    if type(emitter_index) is not int or not 0 <= emitter_index < 7:
        raise ValueError("emitter_index must be an integer from 0 through 6")
    if not isinstance(current_dsp_state, A10DDSPState):
        raise TypeError("current_dsp_state must be an A10DDSPState")
    current_dsp_state.require_confirmed_complete()
    if not isinstance(summation_context, SummationMeasurementContext):
        raise TypeError("summation_context must be a SummationMeasurementContext")
    if not isinstance(acoustic_crossover, AcousticCrossoverConfig):
        raise TypeError("acoustic_crossover must be an AcousticCrossoverConfig")
    if not isinstance(input_device, AudioDevice) or not isinstance(output_device, AudioDevice):
        raise TypeError("input_device and output_device must be selected AudioDevice records")
    if not isinstance(input_format, AudioFormat) or not isinstance(output_format, AudioFormat):
        raise TypeError("input_format and output_format must be driver-confirmed AudioFormat values")
    if type(input_channel) is not int or not 0 <= input_channel < input_format.channels:
        raise SessionPreparationError(
            "selected physical microphone input channel is outside the confirmed input format"
        )
    if input_format.channels > input_device.max_input_channels:
        raise SessionPreparationError("input format exceeds the selected endpoint channel capacity")
    if output_format.channels != 2 or output_format.sample_rate != 48_000 or output_format.dtype != "float32":
        raise SessionPreparationError(
            "measurement playback requires driver-confirmed 48 kHz stereo float32"
        )
    if output_format.channels > output_device.max_output_channels:
        raise SessionPreparationError("output format exceeds the selected endpoint channel capacity")
    if input_device.transient_id == output_device.transient_id:
        raise SessionPreparationError("input and output endpoints must be selected independently")
    if not isinstance(microphone_calibration, MicrophoneCalibration):
        raise SessionPreparationError(
            "load and validate a microphone calibration file before preparing the session"
        )
    if not isinstance(required_repeats, int) or isinstance(required_repeats, bool) or required_repeats < 2:
        raise ValueError("required_repeats must be an integer of at least 2")
    if current_dsp_state.fingerprint() != summation_context.dsp_state_fingerprint:
        raise SessionPreparationError(
            "summation context DSP fingerprint does not match the current confirmed A10D state"
        )

    _require_acoustic_baseline(workflow, emitter_index, acoustic_crossover)
    routing_stage_id, routing_fingerprint = _confirmed_route(workflow, emitter_index)

    # PortAudio indexes are enumeration-local. Bind the session to the
    # best-effort endpoint descriptor instead; never fingerprint transient IDs.
    input_identity = {
        "identity_key": input_device.identity_key,
        "host_api": input_device.host_api,
        "name": input_device.name,
        "max_input_channels": input_device.max_input_channels,
    }
    output_identity = {
        "identity_key": output_device.identity_key,
        "host_api": output_device.host_api,
        "name": output_device.name,
        "max_output_channels": output_device.max_output_channels,
    }
    if input_device.max_input_channels < 1 or output_device.max_output_channels < 2:
        raise SessionPreparationError("selected audio endpoints do not support the required direction")

    identity = {
        "schema": "awave-a10d-session-context-v1",
        "emitter_index": emitter_index,
        "channel_group": A10D_EMITTER_CHANNEL_GROUPS[emitter_index],
        "sweep_channel": _EMITTER_SWEEP_CHANNELS[emitter_index],
        "routing_fingerprint": routing_fingerprint,
        "summation_context_fingerprint": summation_context.fingerprint(),
        "dsp_state_fingerprint": current_dsp_state.fingerprint(),
        "microphone_calibration_fingerprint": microphone_calibration.fingerprint,
        "input_device": input_identity,
        "output_device": output_identity,
        "input_format": _format_payload(input_format),
        "output_format": _format_payload(output_format),
        "microphone_input_channel": input_channel,
        "acoustic_crossover_fingerprint": acoustic_crossover.fingerprint(),
    }
    context_fingerprint = _digest(identity)
    session = MeasurementSession(
        _EMITTER_IDS[emitter_index],
        context_fingerprint=context_fingerprint,
        required_repeats=required_repeats,
        system_context_fingerprint=summation_context.system_context_fingerprint,
        channel_group=A10D_EMITTER_CHANNEL_GROUPS[emitter_index],
        acoustic_crossover=acoustic_crossover,
        summation_context=summation_context,
        sweep_channel=_EMITTER_SWEEP_CHANNELS[emitter_index],
        routing_fingerprint=routing_fingerprint,
        guided_workflow=workflow,
        routing_stage_id=routing_stage_id,
        microphone_calibration_fingerprint=microphone_calibration.fingerprint,
        microphone_calibration_orientation_deg=microphone_calibration.orientation_deg,
        microphone_calibration_source_sha256=microphone_calibration.source_sha256,
        microphone_calibration_source_name=microphone_calibration.source_name,
        session_logger=session_logger,
    )
    # The guided DSP route is already explicitly confirmed. Mirror that
    # evidence into the session's own state machine so level calibration can
    # begin immediately; do not skip either state transition.
    session.routing_prepared()
    session.confirm_routing()
    return session


def prepare_and_add_a10d_emitter_session(
    project: A10DProjectAutosave,
    emitter_index: int,
    **evidence,
) -> MeasurementSession:
    """Prepare and persist a session bound to the exact active project workflow."""
    if not isinstance(project, A10DProjectAutosave):
        raise TypeError("project must be an A10DProjectAutosave")
    session = prepare_a10d_emitter_session(
        project.project.workflow, emitter_index, **evidence
    )
    project.add_session(session)
    return session
