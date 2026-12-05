"""Awave PhaseAlign research prototype."""
from .identification import MimoFirResult, fir_frequency_response, identify_two_input_fir
from .optimizer import AlignmentResult, optimize_alignment
from .signal_protocol import (
    ClockEstimate, MarkerDetection, ProtocolConfig, ProtocolSignal, QualityReport,
    SweepDeconvolution, assess_capture_quality, build_inverse_sweep, build_protocol, deconvolve_log_sweep,
    detect_two_markers, estimate_clock_drift, resample_to_playback_clock,
)
from .workflow import MeasurementState, MeasurementWorkflow

__all__ = [
    "AlignmentResult", "MimoFirResult", "fir_frequency_response",
    "identify_two_input_fir", "optimize_alignment",
    "ClockEstimate", "MarkerDetection", "ProtocolConfig", "ProtocolSignal", "SweepDeconvolution",
    "QualityReport", "assess_capture_quality", "build_inverse_sweep", "build_protocol", "deconvolve_log_sweep",
    "detect_two_markers", "estimate_clock_drift", "resample_to_playback_clock",
    "MeasurementState", "MeasurementWorkflow",
]

from .allpass import AllPassAlignmentResult, AllPassSetting, allpass_response, optimize_allpass_alignment

__all__ += ["AllPassAlignmentResult", "AllPassSetting", "allpass_response", "optimize_allpass_alignment"]
