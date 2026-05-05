# OPT-DEV-006 Kernel-Gated Real-Example Result Note

## 1. Purpose

This note freezes the accepted meaning of `FIX/opt-dev-006-consume-gdn13-cone-excursion-surface-gated-rerun_02`.

The purpose is to record that the kernel-gated optimizer path worked on the bounded GDN13 real-example case, while the accepted single-resonator search surface did not improve the target problem region. This is a successful negative result.

## 2. Accepted provenance

Accepted optimizer result documented here:

- branch: `fix/opt-dev-006-consume-gdn13-cone-excursion-surface-gated-rerun`
- commit: `d0a1fef`
- evidence archive: `accepted_artifacts/fix_opt_dev_006_gdn13_cone_excursion_surface_gated_rerun_acceptance_evidence.tar.gz`

Accepted os-lem dependency consumed by the result:

- os-lem commit: `04a826e`
- accepted os-lem role: GDN13 parity, normalized model packet, and cone-excursion output surface provider for OPT

## 3. Gates consumed

The accepted run consumed all required kernel-owned surfaces before executing the bounded resonator PoC:

- low-frequency parity gate: passed
- normalized model packet gate: passed
- cone-excursion surface gate: passed
- combined gate: passed

The optimizer consumed the following from os-lem-owned exports:

- `model_dict`
- `frequencies_hz`
- `cone_excursion_mm`

The run therefore used kernel-owned parity, kernel-owned normalized model construction, and kernel-owned cone-excursion output. OPT did not use fallback normalization, local model reconstruction, or local cone-excursion reconstruction for the accepted result.

## 4. Accepted result

The bounded resonator PoC executed after all gates passed.

Accepted candidate accounting:

- `candidate_attempted = 24`
- `candidate_successful = 24`
- `candidate_failed = 0`

Accepted score result:

- `baseline_score = -186.6368787561921`
- `best_resonator_enabled_score = -186.6368787561921`
- `score_delta = 0.0`

Accepted best resonator parameters:

```json
{"resonator_area_n": 12.0, "resonator_length_n": 28.0}
```

Accepted bounded problem-region reading:

- no reduction of the `260–340 Hz` dip was observed under the repaired kernel-gated setup.

## 5. Bounded interpretation

This is a successful negative result.

It is not:

- a script failure
- a parity-gate failure
- a normalized-model-packet-gate failure
- a cone-excursion-gate failure
- an optimizer execution failure
- a reason to broaden scope automatically

The correct bounded reading is:

> The kernel-gated optimizer path is now validated for this bounded GDN13 case, but the accepted single-resonator search surface produced no bounded improvement of the `260–340 Hz` dip.

The result is technically successful because the kernel-owned gates passed, OPT consumed the accepted kernel-owned surfaces, and the bounded search executed with truthful candidate accounting. It is acoustically negative because the accepted single-resonator surface did not improve the observed target dip under the frozen score and constraint posture.

## 6. What this establishes

This checkpoint establishes that:

- OPT can consume os-lem-owned low-frequency parity truth.
- OPT can consume os-lem-owned normalized `model_dict`.
- OPT can consume os-lem-owned `frequencies_hz`.
- OPT can consume os-lem-owned `cone_excursion_mm`.
- OPT can run the bounded single-resonator search only after all gates pass.
- OPT can report a truthful negative result without fabricating improvement.

## 7. What this does not establish

This checkpoint does not establish:

- full-band SPL parity
- general HornResp / Akabak equivalence
- broad real-example optimizer maturity
- arbitrary resonator placement
- second-resonator readiness
- topology mutation readiness
- source-slot variation readiness
- geometry search reopening
- broader optimizer platform growth
- `OPT-DEV-007` authorization

## 8. Required non-claims

This note preserves the following non-claims:

- no full-band physical success claim
- no mouth-only SPL claim
- no broad acoustic equivalence claim
- no claim that one resonator can fix this real-example dip
- no claim that the optimizer should now expand search freedom
- no claim that the negative result implies kernel failure

## 9. Consequence for future work

No further optimizer growth is opened by this note. Any next move requires a new bounded control-plane decision.

In particular, this note does not authorize second-resonator work, arbitrary resonator placement, source-slot variation, geometry search reopening, topology mutation, bridge widening, full-band physical claims, or broader optimizer platform growth.

No OPT-DEV-007 or broader optimizer growth is opened by this note.
