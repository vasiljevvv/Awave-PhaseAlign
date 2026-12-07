"""Unified single-capture quality gate.

The gate consolidates existing protocol, FRF and frequency-band checks. It does
not invent thresholds or reinterpret broadband SNR as a full-band pass/fail
criterion. Rejected frequency bands may be masked while the remaining usable
FRF is retained, but contradictory report metadata is never accepted.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CaptureQualityGateReport:
    """Auditable decision for one capture before it enters a measurement series."""

    status: str
    accepted: bool
    blockers: tuple[str, ...]
    warnings: tuple[str, ...]
    usable_band_count: int
    rejected_band_count: int
    usable_frf_bin_count: int

    def __post_init__(self) -> None:
        if self.status not in {"accepted", "limited", "rejected"}:
            raise ValueError("quality gate status must be accepted, limited or rejected")
        if self.accepted != (self.status != "rejected"):
            raise ValueError("quality gate status and accepted flag disagree")
        if self.accepted and self.blockers:
            raise ValueError("an accepted quality gate cannot contain blockers")
        if min(self.usable_band_count, self.rejected_band_count, self.usable_frf_bin_count) < 0:
            raise ValueError("quality gate counts cannot be negative")


def evaluate_capture_quality(analysis) -> CaptureQualityGateReport:
    """Evaluate an end-to-end CaptureAnalysis without mutating its evidence.

    Status meanings:
      accepted — all mandatory checks pass without qualified limitations;
      limited  — a usable FRF remains, but one or more bands were excluded or
                 the broadband diagnostic raised a warning;
      rejected — the capture must not enter the repeatability series.
    """
    blockers: list[str] = []
    warnings: list[str] = []
    usable_bands = 0
    rejected_bands = 0
    usable_bins = 0

    quality = getattr(analysis, "quality_report", None)
    if quality is None:
        blockers.append("missing protocol quality report")
    elif not getattr(quality, "accepted", False):
        reasons = tuple(getattr(quality, "reasons", ()) or ())
        blockers.extend(reasons or ("protocol quality gate rejected the capture",))

    broadband = getattr(analysis, "broadband_snr_report", None)
    if broadband is None:
        blockers.append("missing broadband sweep SNR report")
    elif not getattr(broadband, "accepted", False):
        reasons = tuple(getattr(broadband, "reasons", ()) or ())
        warnings.extend(reasons or ("broadband sweep SNR diagnostic did not pass",))

    frf = getattr(analysis, "frf", None)
    if frf is None:
        blockers.append("missing complex frequency response")
    else:
        try:
            import numpy as np
            frequencies = np.asarray(frf.frequencies_hz, dtype=np.float64)
            transfer = np.asarray(frf.transfer, dtype=np.complex128)
            valid = np.asarray(frf.valid_bins, dtype=bool)
            if (frequencies.ndim != 1 or transfer.shape != frequencies.shape
                    or valid.shape != frequencies.shape):
                blockers.append("complex FRF arrays have inconsistent dimensions")
            else:
                usable_bins = int(np.count_nonzero(
                    valid & np.isfinite(frequencies)
                    & np.isfinite(transfer.real) & np.isfinite(transfer.imag)
                ))
                if usable_bins < 3:
                    blockers.append("fewer than three finite valid complex FRF bins remain")
        except (TypeError, ValueError, AttributeError):
            blockers.append("complex FRF arrays cannot be validated")

    frequency_report = getattr(analysis, "frequency_snr_report", None)
    if frequency_report is None:
        blockers.append("missing frequency-dependent SNR report")
    else:
        bands = tuple(getattr(frequency_report, "bands", ()) or ())
        if not bands:
            blockers.append("frequency-dependent SNR report contains no bands")
        else:
            usable_bands = sum(1 for band in bands if getattr(band, "accepted", False))
            rejected_bands = len(bands) - usable_bands
            summary_accepted = getattr(frequency_report, "accepted", None)
            all_bands_accepted = rejected_bands == 0
            if summary_accepted is not all_bands_accepted:
                blockers.append("frequency-dependent SNR summary contradicts its band results")
            for band in bands:
                if not getattr(band, "accepted", False):
                    reason = getattr(band, "reason", None)
                    low = getattr(band, "low_hz", None)
                    high = getattr(band, "high_hz", None)
                    label = f"{low:g}-{high:g} Hz" if isinstance(low, (int, float)) and isinstance(high, (int, float)) else "frequency band"
                    warnings.append(f"{label} excluded: {reason or 'band SNR rejected'}")
            if usable_bands == 0:
                blockers.append("no frequency band passed the SNR and stationarity checks")

    try:
        baseline_ready = analysis.capture_quality_ready
        if not isinstance(baseline_ready, bool):
            blockers.append("capture readiness flag is not boolean")
        elif not baseline_ready and not blockers:
            blockers.append("capture failed the existing FRF/SNR structural readiness checks")
    except Exception as exc:
        blockers.append(f"capture readiness validation failed: {type(exc).__name__}")

    # A rejected broadband estimate is intentionally a warning: it is a
    # whole-sweep diagnostic and must not override valid band-limited FRF data.
    blockers = list(dict.fromkeys(blockers))
    warnings = list(dict.fromkeys(warnings))
    accepted = not blockers
    status = "rejected" if not accepted else ("limited" if warnings else "accepted")
    return CaptureQualityGateReport(
        status=status,
        accepted=accepted,
        blockers=tuple(blockers),
        warnings=tuple(warnings),
        usable_band_count=int(usable_bands),
        rejected_band_count=int(rejected_bands),
        usable_frf_bin_count=int(usable_bins),
    )
