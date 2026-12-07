"""Unified single-capture quality gate.

The gate consolidates protocol, complex-FRF and frequency-band checks. It
preserves usable band-limited data, but rejects malformed or contradictory
evidence rather than allowing a plausible-looking report to pass.
"""
from __future__ import annotations

from dataclasses import dataclass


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
    """Evaluate capture evidence without mutating or repairing that evidence.

    A broadband SNR warning does not invalidate a usable band-limited FRF.
    Malformed frequency grids, masks, band definitions, or contradictory
    summaries are blockers because their validity cannot be established.
    """
    import numpy as np

    blockers: list[str] = []
    warnings: list[str] = []
    usable_bands = rejected_bands = usable_bins = 0

    quality = getattr(analysis, "quality_report", None)
    if quality is None:
        blockers.append("missing protocol quality report")
    elif getattr(quality, "accepted", None) is not True:
        reasons = tuple(getattr(quality, "reasons", ()) or ())
        blockers.extend(reasons or ("protocol quality gate rejected the capture",))

    broadband = getattr(analysis, "broadband_snr_report", None)
    if broadband is None:
        blockers.append("missing broadband sweep SNR report")
    elif getattr(broadband, "accepted", None) is not True:
        reasons = tuple(getattr(broadband, "reasons", ()) or ())
        warnings.extend(reasons or ("broadband sweep SNR diagnostic did not pass",))

    frf = getattr(analysis, "frf", None)
    if frf is None:
        blockers.append("missing complex frequency response")
    else:
        try:
            frequencies = np.asarray(frf.frequencies_hz, dtype=np.float64)
            transfer = np.asarray(frf.transfer, dtype=np.complex128)
            raw_valid = np.asarray(frf.valid_bins)
            if raw_valid.dtype != np.bool_:
                blockers.append("complex FRF validity mask must be boolean")
            elif (frequencies.ndim != 1 or len(frequencies) < 3
                  or transfer.shape != frequencies.shape
                  or raw_valid.shape != frequencies.shape):
                blockers.append("complex FRF arrays have inconsistent dimensions")
            elif (not np.all(np.isfinite(frequencies))
                  or np.any(frequencies < 0)
                  or np.any(np.diff(frequencies) <= 0)):
                blockers.append("complex FRF frequency grid must be finite, non-negative and strictly increasing")
            else:
                usable = (
                    raw_valid & (frequencies > 0)
                    & np.isfinite(transfer.real)
                    & np.isfinite(transfer.imag)
                )
                if np.any(raw_valid & (frequencies <= 0)):
                    blockers.append("complex FRF validity mask includes a non-positive frequency bin")
                usable_bins = int(np.count_nonzero(usable))
                if usable_bins < 3:
                    blockers.append("fewer than three finite valid complex FRF bins remain")
                elif np.any(raw_valid & ~usable):
                    warnings.append("non-finite FRF bins were excluded by the validity check")
        except (TypeError, ValueError, AttributeError, OverflowError):
            blockers.append("complex FRF arrays cannot be validated")

    frequency_report = getattr(analysis, "frequency_snr_report", None)
    if frequency_report is None:
        blockers.append("missing frequency-dependent SNR report")
    else:
        bands = tuple(getattr(frequency_report, "bands", ()) or ())
        if not bands:
            blockers.append("frequency-dependent SNR report contains no bands")
        else:
            previous_high = 0.0
            band_results_valid = True
            for index, band in enumerate(bands):
                low = getattr(band, "low_hz", None)
                high = getattr(band, "high_hz", None)
                snr = getattr(band, "snr_db", None)
                accepted_band = getattr(band, "accepted", None)
                valid_bounds = (
                    isinstance(low, (int, float)) and not isinstance(low, bool)
                    and isinstance(high, (int, float)) and not isinstance(high, bool)
                    and np.isfinite(low) and np.isfinite(high)
                    and low > 0 and high > low and low >= previous_high
                )
                if not valid_bounds:
                    blockers.append(f"frequency-dependent SNR band {index + 1} has invalid, overlapping or unordered boundaries")
                    band_results_valid = False
                else:
                    previous_high = float(high)
                if not isinstance(accepted_band, (bool, np.bool_)):
                    blockers.append(f"frequency-dependent SNR band {index + 1} has no boolean acceptance result")
                    band_results_valid = False
                signal_power = getattr(band, "signal_power", None)
                noise_power = getattr(band, "noise_power", None)
                valid_powers = (
                    isinstance(signal_power, (int, float))
                    and not isinstance(signal_power, bool)
                    and np.isfinite(signal_power) and signal_power >= 0
                    and isinstance(noise_power, (int, float))
                    and not isinstance(noise_power, bool)
                    and np.isfinite(noise_power) and noise_power >= 0
                )
                if not valid_powers:
                    blockers.append(f"frequency-dependent SNR band {index + 1} has invalid signal/noise power")
                    band_results_valid = False
                if isinstance(snr, bool) or not isinstance(snr, (int, float)) or np.isnan(snr):
                    blockers.append(f"frequency-dependent SNR band {index + 1} has an invalid SNR value")
                    band_results_valid = False
                elif accepted_band is True and not np.isfinite(snr):
                    # An infinite positive SNR is mathematically valid when the
                    # estimated quiet-window noise power is exactly zero (within
                    # the estimator's numerical floor) and signal power exists.
                    # It must not be used to conceal missing/invalid power data.
                    ideal_silence = (
                        valid_powers and np.isposinf(snr)
                        and noise_power <= 1e-30 and signal_power > 1e-30
                    )
                    if not ideal_silence:
                        blockers.append(f"accepted frequency-dependent SNR band {index + 1} has an inconsistent non-finite SNR value")
                        band_results_valid = False
                if accepted_band is False and not (
                    isinstance(getattr(band, "reason", None), str)
                    and getattr(band, "reason").strip()
                ):
                    warnings.append(f"frequency band {index + 1} was rejected without a diagnostic reason")

            usable_bands = sum(
                1 for band in bands if getattr(band, "accepted", False) is True
            )
            rejected_bands = len(bands) - usable_bands
            summary_accepted = getattr(frequency_report, "accepted", None)
            all_bands_accepted = rejected_bands == 0
            if not isinstance(summary_accepted, (bool, np.bool_)):
                blockers.append("frequency-dependent SNR summary has no boolean acceptance result")
            elif band_results_valid and bool(summary_accepted) is not all_bands_accepted:
                blockers.append("frequency-dependent SNR summary contradicts its band results")

            for band in bands:
                if getattr(band, "accepted", False) is False:
                    reason = getattr(band, "reason", None)
                    low = getattr(band, "low_hz", None)
                    high = getattr(band, "high_hz", None)
                    label = (
                        f"{low:g}-{high:g} Hz"
                        if isinstance(low, (int, float)) and isinstance(high, (int, float))
                        else "frequency band"
                    )
                    warnings.append(f"{label} excluded: {reason or 'band SNR rejected'}")
            if usable_bands == 0:
                blockers.append("no frequency band passed the SNR and stationarity checks")

    try:
        baseline_ready = analysis.capture_quality_ready
        if not isinstance(baseline_ready, (bool, np.bool_)):
            blockers.append("capture readiness flag is not boolean")
        elif not baseline_ready and not blockers:
            blockers.append("capture failed the existing FRF/SNR structural readiness checks")
    except Exception as exc:
        blockers.append(f"capture readiness validation failed: {type(exc).__name__}")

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
