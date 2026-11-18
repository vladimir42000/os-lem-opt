# Studio bounded geometry contract

New development branch: `feat/studio-bounded-geometry`, based on the preserved
OPT-DEV-006 result-note line. Historical resonator experiments are unchanged.
The current user-authorised scope is bounded BR/TL geometry search in Studio.

`os_lem_opt.workshop.candidate_plan` generates reproducible stratified numeric
vectors. `evaluate` scores the exact Studio simulation response, accepting a
configurable frequency band, absolute flat SPL target, maximum volume and peak
excursion. It uses complete combined SPL preferentially, never treats missing
excursion as zero, and keeps feasibility distinct from response error.

OPT owns neither graph compilation nor model mutation. Studio constrains editable
fields to BR/TL geometry, compiles via its existing translator and calls its normal
kernel runner. No new topology, source-slot semantics, resonator, acoustic formula,
or density calibration lives in this module. Group delay is reported, not scored.

Install with `python -m pip install -e .` in Studio's backend environment. The new
workshop module has only standard-library dependencies. Existing experimental
modules retain their prior environment requirements.

Validation: 11 new contract tests; Studio parity tests with real BR, TL and stuffed
TL models; live deterministic BR/TL searches; frontend Apply/Memorise/Undo and
cancellation tests. Full usage and limits are documented in Studio's
`docs/studio_bounded_geometry_optimisation.md`. External simulator comparisons and
finer-grid candidate validation remain subsequent work.
