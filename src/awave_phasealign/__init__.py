"""Awave PhaseAlign research prototype."""
from .identification import MimoFirResult, fir_frequency_response, identify_two_input_fir
from .optimizer import AlignmentResult, optimize_alignment

__all__ = [
    "AlignmentResult",
    "MimoFirResult",
    "fir_frequency_response",
    "identify_two_input_fir",
    "optimize_alignment",
]

from .allpass import AllPassAlignmentResult, AllPassSetting, allpass_response, optimize_allpass_alignment

__all__ += ["AllPassAlignmentResult", "AllPassSetting", "allpass_response", "optimize_allpass_alignment"]
