# Generic adaptive Studio search

`os_lem_opt.adaptive.AdaptiveSession` provides a bounded ask/tell worker around
SciPy Differential Evolution followed by up to three bounded Powell starts.
Studio provides numeric bounds and returns score/feasibility for each token.
OPT never constructs a model, interprets acoustic topology or computes acoustics.
This entry point is separate from the historical kernel-gated OPT-DEV-006 chain.

Normalized vectors, seeded population, cached evaluations, per-stage budgets and
separated local starts keep execution bounded and reproducible within a fixed
numeric environment. Geometry bounds are narrowed by 10% of their original span
around each local start; `local_wide` variables use 25%. Infeasible candidates
receive a fixed penalty and are never local starts. All-infeasible populations
may terminate early and yield no result. No global-optimum claim is made.

One outstanding token per job; malformed/stale/nonfinite replies are rejected.
Cancellation or 60-second reply expiry wakes and stops the worker. Studio caps
concurrent sessions and retains completed responses briefly for retrieval.

The package declares NumPy and SciPy dependencies. Tests in test_adaptive.py cover
repeatability, budget bounds, local improvement on a convex fixture, cancellation,
expiry, invalid replies and all-infeasible search. Studio owns end-to-end acoustic
and user-interface verification, documented in br_alignments_and_adaptive_tl.md.
