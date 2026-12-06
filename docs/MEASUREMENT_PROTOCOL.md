# Measurement protocol — Awave PhaseAlign

## Purpose and limits

This document defines the accepted measurement order for the seven physical
emitters connected to an Awave A10D. The protocol is intended to preserve a
common acoustic time reference and to validate measured group summation in the
complex domain.

PhaseAlign does not replace REW's initial amplitude-response, acoustic
crossover, or EQ work. Those settings are treated as the fixed baseline during
phase/time alignment. The application does not write settings to the DSP.

A measurement at one microphone position validates the acoustic result at that
position only; it is not proof of uniform behavior throughout the cabin.

## Physical emitter order

| Index | Emitter | A10D output |
| --- | --- | --- |
| 0 | CDT ES-02A left | 1 |
| 1 | CDT ES-02A right | 2 |
| 2 | Best Balance R6 left | 3 |
| 3 | Best Balance R6 right | 4 |
| 4 | Tonemix ICN-6MW left | 5 |
| 5 | Tonemix ICN-6MW right | 6 |
| 6 | Recoil PW10D2 subwoofer | linked 7–8 |

The subwoofer is one physical emitter, not two independent channels.

## Acoustic timing reference and routing

The right CDT ES-02A is the fixed acoustic timing-reference source. Every
reference marker is reproduced through the right input channel and the right
CDT. Markers are played sequentially before and after the target sweep; they
are not emitted simultaneously with it.

For an individual capture, only the target emitter reproduces the sweep. The
right CDT reproduces only the short reference markers, except when the right
CDT itself is the target of the sweep.

| Capture | Sweep routing | Reference marker |
| --- | --- | --- |
| CDT left | Left input | Right CDT via right input |
| CDT right | Right input | Right CDT via right input; marker and sweep are sequential |
| R6 left | Left input | Right CDT via right input |
| R6 right | Left input | Right CDT via right input |
| Tonemix left | Left input | Right CDT via right input |
| Tonemix right | Left input | Right CDT via right input |
| Subwoofer | Left input; linked outputs 7–8 | Right CDT via right input |

The right CDT is not modeled as two independent emitters during its own
measurement. Its marker and target sweep are two sequential signal segments
from the same physical source.

## Accepted measurement sequence

1. **REW baseline.** Complete individual amplitude-response tuning, acoustic
   HPF/LPF selection, and amplitude summation/overlap. Record each emitter's
   acoustic HPF and LPF (frequency, filter type and slope; OFF must be explicit).
   PhaseAlign does not alter this baseline.
2. **Initial individual captures.** Measure all seven emitters using the
   routing table above. Each series must pass capture-quality and repeatability
   checks before it is eligible for optimization.
3. **Global alignment calculation.** Calculate the joint seven-emitter
   recommendation. The right CDT remains the fixed acoustic timing reference.
4. **Manual DSP entry.** The user enters delay, polarity and phase-rotation
   recommendations into the A10D manually. The application does not write to
   the DSP.
5. **Verification individual captures.** Re-measure all seven emitters after
   the manual changes. These captures establish the actual post-adjustment
   state used for group checks.
6. **Stereo-pair checks.**
   - CDT left + right: both channels reproduce the sweep; the right CDT also
     remains the marker source, with marker and sweep sequential.
   - R6 left + right: sweep through the left input, both R6 emitters active;
     marker through the right CDT.
   - Tonemix left + right: sweep through the left input, both Tonemix emitters
     active; marker through the right CDT.
7. **Crossover-region group checks.**
   - Subwoofer + both front R6: sweep through the left input; marker through
     the right CDT.
   - Both front R6 + both CDT: sweep through the left input; marker through
     the right CDT.
8. **Final report.** Present individual responses, pair/group measurements,
   predicted complex sums, measured complex sums, residuals, and capture
   quality/repeatability evidence.

During every group sweep, only the intended group is active, in addition to
the sequential reference marker. The right CDT is an active group participant
when it belongs to that group.

## Complex summation validation

For each frequency bin, the predicted group response is the complex sum of
the corresponding individual transfer functions:

`H_pred(f) = H_1(f) + H_2(f) + \ldots + H_n(f)`.

The predicted response must not be formed by adding magnitudes. Magnitude-only
addition discards phase and cannot represent constructive or destructive
interference.

A valid comparison requires all individual and group captures to share:

- the same microphone position and orientation;
- the same acoustic reference speaker and unchanged reference path;
- the same timebase-reference method, marker definition, timing estimator and drift-correction configuration;
- the same frequency grid and compatible time/phase reference;
- unchanged DSP settings and processing state between the individual and
  group capture sets;
- the same fixed right-CDT reference-marker playback level, signal-chain
  calibration and no hidden AGC or gain changes;
- an exact frequency-grid identity, not merely an equal number of bins.

Every individual `MeasurementSession` participating in the
seven-emitter system optimizer must carry the complete immutable
`SummationMeasurementContext`. The optimizer rejects a missing context and
requires all seven context fingerprints to be identical before optimization.
The legacy `system_context_fingerprint` string is not a substitute for this
object.

The context's `playback_level_dbfs` (also exposed as
`reference_marker_level_dbfs`) is the fixed digital peak level of the right-CDT
timing markers. It is not the per-emitter sweep level, acoustic SPL, or the DSP
or computer hardware master-volume setting. Each emitter has its own fixed
sweep-level calibration, because speaker sensitivity and usable microphone
SNR differ. The exact generated sweep is the denominator of the complex FRF
(`H(f)=Y(f)/X(f)`), so the known digital sweep amplitude is normalized out
when estimating transfer response. The capture pipeline checks that the
played sweep has the exact calibrated level for that emitter. A context-bound
session cannot be restarted after a failed series without an explicitly
supplied new full context and a fresh level calibration.

This normalization is valid only to the extent that the acoustic/electronic
chain is linear and time-invariant over the levels being compared. It does not
remove loudspeaker compression, limiter action, clipping, level-dependent DSP
processing, or other nonlinear behavior. Those effects require a separate
multi-level linearity check before group-summation validation can be considered
complete.

The context records system identity, microphone position, reference path, a
separate timebase-reference fingerprint, DSP state, playback-level reference
and exact digital playback level in dBFS, signal chain and the hash of the
exact ordered frequency grid. The timebase fingerprint identifies the
marker/timebase method and its estimator / drift-correction configuration; it
is not interchangeable with the physical reference-path fingerprint. A
matching bin count alone is not sufficient. Active-emitter routing is not
required to be identical: it necessarily changes between an individual
capture and a group capture and is instead checked against the accepted
routing protocol.

If any invariant is not established, the comparison is rejected before
calculating residuals. A large residual from a compatible capture set is
diagnostic evidence, not an automatic verdict of a faulty speaker or DSP.

The report distinguishes two views:

- **Common-band unweighted residual:** preserves discrepancies across all
  jointly valid bins, including regions dominated by one emitter.
- **Overlap-weighted metrics:** emphasize bins where multiple emitters make
  comparable measured contributions. The weighting is derived from measured
  responses, not from nominal crossover frequencies.

Neither metric is a pass/fail threshold. Near a deep predicted cancellation,
phase can become undefined or highly sensitive to noise; phase error must be
omitted when either compared complex magnitude is too small.

## Interpretation constraints

- Nominal acoustic crossover metadata describe the intended baseline; they do
  not prove the actual acoustic overlap. Measured complex responses remain
  authoritative.
- Do not infer a filter transfer function solely from a text label or nominal
  slope.
- Do not optimize the subwoofer against one isolated frequency. Evaluate the
  actual measured overlap region with both front midbass drivers.
- Do not infer polarity solely from the first visible impulse excursion.
- Do not treat a single microphone position as a cabin-wide validation.
- Any change to microphone position, reference path, timebase method, DSP state,
  signal chain, or fixed reference-marker level invalidates the shared context
  and requires a new compatible measurement set. Per-emitter sweep levels are
  separately calibrated and fixed within each emitter's repeat series.
  Routing must match the specific individual/group capture pattern in the
  accepted protocol; its expected differences between those patterns are not
  themselves a context mismatch.


## Multi-level linearity diagnostic

Before a measured complex FRF is used to validate a group sum, the same
physical emitter must be measured at two calibrated sweep levels.
Each sweep is normalized by its own exact generated digital excitation
X(f); for a linear time-invariant path, changing the playback level scales
both the captured response and excitation equally and leaves H(f)=Y(f)/X(f)
unchanged.

The current diagnostic compares two FRFs only when their frequency grids,
phase/time origins, measurement-context fingerprints, and acoustic
reference-path fingerprints match. It reports per-bin magnitude and wrapped
phase residuals, common valid-bin coverage, and the maximum/RMS deviations.
Bins invalid in either capture or too close to zero response are excluded.

The diagnostic requires explicit magnitude and phase tolerances. They are not
universal constants and must not be selected merely to make a test pass. Set
them only after collecting repeated captures at fixed level and geometry:
estimate the repeatability distribution separately from the multi-level
difference, then allocate an explicit uncertainty margin for microphone,
clock correction, noise, and routing. A linearity decision must be marked
inconclusive when common valid spectral coverage is insufficient.

This check is distinct from repeatability:
- Repeatability asks whether repeated captures at one fixed level agree.
- Linearity asks whether normalized complex FRFs agree across different
  calibrated levels.
- Neither check proves absence of all distortion; it only tests level
dependence visible in the measured band, at the selected microphone
position and operating conditions.

The session workflow now stores an auditable two-level validation record. Each
level requires at least two independent FRFs and passes its own repeatability
assessment before the level means are compared. A minimum separation between the two calibrated levels is also mandatory.
Threshold values and a non-empty threshold-basis description/fingerprint are mandatory inputs; the
optimizer rejects missing, stale, rejected or inconclusive evidence. The
current API accepts completed FRFs and their declared levels from its caller;
connecting those records directly to the hardware capture orchestration and
calibration UI remains a separate integration task. Synthetic test thresholds
are not production recommendations.
