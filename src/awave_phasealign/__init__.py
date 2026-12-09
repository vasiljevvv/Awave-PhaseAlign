"""Awave PhaseAlign research prototype."""
from .acoustic_crossover import (
    AcousticCrossoverConfig, AcousticFilter, CrossoverTrendDiagnostic,
    acoustic_crossover_system_fingerprint, diagnose_acoustic_crossover_trends,
)
from .identification import MimoFirResult, fir_frequency_response, identify_two_input_fir
from .excitation import GeneratedProbe, ProbeSpec, generate_probe, generate_timing_marker
from .audio_backend import AudioBackend, AudioBlock, AudioDevice, AudioFormat, CaptureDiagnostics, PlaybackDiagnostics
from .wasapi_backend import AudioBackendError, PortAudioWindowsBackend
from .stream_monitor import CaptureStreamMonitor, StreamIntegrityReport, StreamMonitorConfig
from .optimizer import AlignmentResult, optimize_alignment
from .global_optimizer import EmitterAlignment, SystemAlignmentResult, optimize_system_alignment
from .signal_protocol import (
    CaptureAnalysis, ClockEstimate, ComplexFrequencyResponse, MarkerDetection, ProtocolConfig, ProtocolSignal, QualityReport,
    SweepDeconvolution, assess_capture_quality, build_inverse_sweep, build_protocol, deconvolve_log_sweep,
    analyze_capture, compute_complex_frf, compute_complex_frf_from_sweep, detect_two_markers, estimate_clock_drift, estimate_sweep_start_sample, resample_to_playback_clock, resample_nominal_sample_rate,
)
from .workflow import MeasurementState, MeasurementWorkflow
from .guided_workflow import DSPConfigurationSnapshot, GuidedWorkflow, WorkflowAction, WorkflowJournalEntry, WorkflowStage
from .session_logging import SessionLogger
from .session_log_controller import SessionLogController
from .a10d_dsp_state import A10DDSPState, A10DEmitterDSPState
from .a10d_guided_plan import (A10DAlignmentPhase, build_rew_dsp_adjustment_stage, build_a10d_alignment_sequence, build_acoustic_crossover_metadata_stage, build_a10d_measurement_workflow_stages, build_dsp_adjustment_stage, build_front_alignment_followup_stages, build_group_routing_stage, build_individual_routing_stage, build_rear_fill_guidance_stage, build_final_rear_fill_routing_stage)
from .rear_fill import DEFAULT_REAR_FILL_POLICY, RearFillPolicy
from .session import CaptureQualitySnapshot, LinearityCaptureEvidence, MeasurementSession, SessionLinearityValidation, SessionRepeatabilityResult
from .session_archive import SessionArchiveError, load_measurement_session, save_measurement_session
from .project_archive import A10DProject, ProjectArchiveError, load_a10d_project, save_a10d_project
from .project_autosave import A10DProjectAutosave, ProjectAutosaveError, ProjectAutosaveStatus
from .system_session_optimizer import optimize_measured_system
from .group_session import GroupCaptureEvidence, GroupLevelCalibrationEvidence, GroupMeasurementResult, GroupMeasurementSession, IndividualEmitterEvidence, SystemSummationReport, build_system_summation_report
from .summation_context import (
    SummationMeasurementContext, frequency_grid_fingerprint,
    require_compatible_summation_contexts,
)
from .summation_diagnostics import (
    A10D_SUMMATION_GROUPS, ComplexSummationDiagnostic, diagnose_complex_summation,
)
from .capture_pipeline import CapturePipelineError, CapturePipelineResult, execute_group_protocol_capture, execute_protocol_capture
from .level_probe_capture import LevelProbeSignal, build_band_limited_level_probe, execute_level_probe_capture
from .quality import (
    EssHarmonicLevel, EssHarmonicReport, FrequencyBandSnr, FrequencyDependentSnrReport, IrTailReport, MeasurementSeries, RepeatabilityReport, SweepSnrReport,
    assess_broadband_sweep_snr, assess_ess_harmonic_levels, assess_frequency_dependent_snr, assess_ir_tail, assess_repeatability,
)
from .level_calibration import (
    LevelCalibrationConfig, LevelCalibrationResult, LevelProbeReport,
    calibrate_playback_level, calibration_is_reusable,
)
from .system_level_calibration import (
    EmitterLevelTarget, SystemLevelCalibrationResult, calibrate_system_levels,
)

__all__ = [
    "AcousticFilter", "AcousticCrossoverConfig", "CrossoverTrendDiagnostic",
    "acoustic_crossover_system_fingerprint", "diagnose_acoustic_crossover_trends",
    "AlignmentResult", "MimoFirResult", "fir_frequency_response",
    "GeneratedProbe", "ProbeSpec", "generate_probe", "generate_timing_marker",
    "AudioBackend", "AudioBlock", "AudioDevice", "AudioFormat", "CaptureDiagnostics", "PlaybackDiagnostics",
    "AudioBackendError", "PortAudioWindowsBackend",
    "CaptureStreamMonitor", "StreamIntegrityReport", "StreamMonitorConfig",
    "identify_two_input_fir", "optimize_alignment", "EmitterAlignment", "SystemAlignmentResult", "optimize_system_alignment",
    "CaptureAnalysis", "ClockEstimate", "ComplexFrequencyResponse", "MarkerDetection", "ProtocolConfig", "ProtocolSignal", "SweepDeconvolution",
    "QualityReport", "assess_capture_quality", "build_inverse_sweep", "build_protocol", "deconvolve_log_sweep",
    "analyze_capture", "compute_complex_frf", "compute_complex_frf_from_sweep", "detect_two_markers", "estimate_clock_drift", "estimate_sweep_start_sample", "resample_to_playback_clock", "resample_nominal_sample_rate",
    "RearFillPolicy", "DEFAULT_REAR_FILL_POLICY",
    "DSPConfigurationSnapshot", "A10DDSPState", "A10DEmitterDSPState", "GuidedWorkflow", "WorkflowAction", "WorkflowJournalEntry", "WorkflowStage", "SessionLogger", "SessionLogController",
    "A10DAlignmentPhase", "build_rew_dsp_adjustment_stage", "build_a10d_alignment_sequence", "build_acoustic_crossover_metadata_stage", "build_a10d_measurement_workflow_stages", "build_dsp_adjustment_stage", "build_front_alignment_followup_stages", "build_group_routing_stage", "build_individual_routing_stage", "build_rear_fill_guidance_stage", "build_final_rear_fill_routing_stage",
    "MeasurementState", "MeasurementWorkflow", "MeasurementSession", "CaptureQualitySnapshot", "SessionArchiveError", "save_measurement_session", "load_measurement_session", "A10DProject", "ProjectArchiveError", "save_a10d_project", "load_a10d_project", "GroupCaptureEvidence", "GroupLevelCalibrationEvidence", "GroupMeasurementResult", "GroupMeasurementSession", "IndividualEmitterEvidence", "SystemSummationReport", "build_system_summation_report", "LinearityCaptureEvidence", "SessionLinearityValidation", "SessionRepeatabilityResult", "optimize_measured_system",
    "A10D_SUMMATION_GROUPS", "ComplexSummationDiagnostic", "diagnose_complex_summation",
    "SummationMeasurementContext", "frequency_grid_fingerprint", "require_compatible_summation_contexts",
    "CapturePipelineError", "CapturePipelineResult", "execute_group_protocol_capture", "execute_protocol_capture",
    "LevelProbeSignal", "build_band_limited_level_probe", "execute_level_probe_capture", "MeasurementSeries", "RepeatabilityReport", "SweepSnrReport",
    "assess_broadband_sweep_snr", "assess_ess_harmonic_levels", "assess_frequency_dependent_snr", "assess_ir_tail", "assess_repeatability", "IrTailReport", "FrequencyBandSnr", "FrequencyDependentSnrReport", "EssHarmonicLevel", "EssHarmonicReport",
    "LevelCalibrationConfig", "LevelCalibrationResult", "LevelProbeReport",
    "calibrate_playback_level", "calibration_is_reusable",
    "EmitterLevelTarget", "SystemLevelCalibrationResult", "calibrate_system_levels",
]

from .allpass import AllPassAlignmentResult, AllPassSetting, allpass_response, optimize_allpass_alignment

__all__ += ["AllPassAlignmentResult", "AllPassSetting", "allpass_response", "optimize_allpass_alignment"]


from .rew_system_optimizer import RewSystemMeasurements, optimize_rew_system

__all__ += ["RewSystemMeasurements", "optimize_rew_system"]
