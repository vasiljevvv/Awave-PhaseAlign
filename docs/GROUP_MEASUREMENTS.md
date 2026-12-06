# Group measurement protocol

## Purpose

Group measurements validate acoustic summation after the individual emitters have
been measured and the manual A10D corrections have been entered. They do not
replace the individual measurements and do not alter the REW amplitude/EQ
baseline. The comparison is performed on complex FRFs:

\[
H_{group,predicted}(f)=\sum_{i\in G}H_i(f)
\]

The measured group FRF is compared with this prediction. Summing magnitude
responses is not a valid substitute.

## Physical routing contract

Emitter indices follow physical A10D order: 0 CDT-L, 1 CDT-R, 2 front R6-L,
3 front R6-R, 4 rear Tonemix-L, 5 rear Tonemix-R, 6 subwoofer.

| Group | Active emitters | Sweep input |
|---|---:|---|
| CDT stereo | 0, 1 | Left and right simultaneously, identical synchronized sweep |
| Front midbass stereo | 2, 3 | Left only; both emitters enabled by confirmed DSP routing |
| Rear midbass stereo | 4, 5 | Left only; both emitters enabled by confirmed DSP routing |
| Sub + front midbass | 2, 3, 6 | Left only; all three emitters enabled by confirmed DSP routing |
| Front midbass + CDT | 0, 1, 2, 3 | Left and right simultaneously; CDT-L and both R6 retain their left-input routes, CDT-R retains its right-input route |

The right CDT timing marker remains on the right input and is played before and
after the sweep. In the CDT stereo group, both channels receive the same sweep
during the sweep interval; the right-channel markers occur outside that
interval. The dual-channel sweep is valid for a direct complex sum only because
the two digital excitation waveforms are sample-identical and phase-synchronous.

The front-midbass-plus-CDT group uses both synchronized input channels. This is
necessary because the individual measurement contract uses the left input for
CDT-L and both R6 emitters, but the right input for CDT-R. A left-only group
sweep would change the excitation route of CDT-R and invalidate a direct
complex-sum comparison. For all remaining groups, a left-only sweep is valid
only when the user has confirmed that the configured A10D routing drives every
listed active emitter from that input. The application cannot infer physical
output wiring from a USB recording.

## Compatibility gates

Individual and group captures must share the exact summation-context fingerprint:
vehicle/system identity, microphone position, right-CDT reference path, timebase,
DSP state after manual entry, marker level, signal chain and exact frequency grid.

Each included emitter must have accepted multi-level linearity evidence. The
group sweep level must lie inside the tested low/high excitation interval for
every emitter in the group. Group repeats use one unchanged level, route, DSP
state, microphone position and phase time origin.

The group executor creates a short-lived capture carrier and does not commit the
group FRF to any single-emitter measurement series. Group evidence is stored
separately by GroupMeasurementSession.

## Interpretation

The diagnostic reports complex residuals, magnitude/phase disagreement,
contribution balance and cancellation descriptors. It intentionally does not
apply an unvalidated production pass/fail threshold. A large residual is a
reason to investigate routing, level linearity, reference-path stability,
repeatability, or timing; it does not identify a unique cause.

A measurement at one microphone position validates only that position.

## Integration boundary

The synchronized dual-channel protocol, analyzer, group capture executor and
group evidence/diagnostic model are implemented. The user-facing routing
confirmation UI and the conversion of post-correction individual verification
series into IndividualEmitterEvidence remain integration work. Until those
steps exist, the group API is not a complete user workflow and must not be
presented as hardware-validated.


## Per-emitter excitation-route compatibility

Each individual emitter record retains its confirmed input channel and a
fingerprint for the DSP route that carried its sweep. Group calibration records
the corresponding route separately for every active emitter. A group FRF is
still retained and assessed for repeatability when routes differ, but its
predicted complex-sum comparison is withheld. In particular, CDT-R measured
individually from the right input cannot be compared directly with a group
capture that excites CDT-R from the left input. A user-confirmed aggregate
routing label is not a substitute for these per-emitter route identities.
