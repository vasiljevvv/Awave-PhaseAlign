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
- a consistent playback-level reference, signal-chain calibration and no
  hidden AGC or gain changes;
- an exact frequency-grid identity, not merely an equal number of bins.

Every individual `MeasurementSession` participating in the
seven-emitter system optimizer must carry the complete immutable
`SummationMeasurementContext`. The optimizer rejects a missing context and
requires all seven context fingerprints to be identical before optimization.
The legacy `system_context_fingerprint` string is not a substitute for this
object.

The session checks the context against acquisition evidence: the exact ordered
frequency-grid hash is recomputed from each accepted FRF, and the selected
digital playback peak level is compared with `playback_level_dbfs` from the
context. This value is the digital playback input level in dBFS, not acoustic
SPL and not the DSP or computer hardware master-volume setting. A context-bound
session cannot be restarted after a failed series without an explicitly
supplied new full context and a fresh level calibration.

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
  signal chain, or digital playback level invalidates the shared context and
  requires a new compatible measurement set. Routing must match the specific
  individual/group capture pattern in the accepted protocol; its expected
  differences between those patterns are not themselves a context mismatch.
