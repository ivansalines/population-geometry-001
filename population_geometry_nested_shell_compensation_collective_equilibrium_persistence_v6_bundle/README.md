# Population Geometry v6 — Nested-Shell Compensation & Collective Equilibrium Persistence Audit

## Scope
This is a numerical diagnostic of the discrete parameter-space energy surface. It neither tests time evolution nor establishes a physical stability radius. All input is inherited from v3 and v5. No fresh solver trajectories are required. The v3 and v5 output manifests are authenticated (12 and 13 entries in the supplied datasets); the v5 genealogy must refer to the v3 manifest. The complete v5 root and term replay is checked before completion. Inputs may be output directories or full sendback ZIPs. The original source energies are not part of this bundle; retain the authenticated parents for reproducibility.

## Method
For each v5 root of a window of width 2–8, pair unit-pair contributions at equal distance from its midpoint (an odd width has a singleton center). Measure signed shell residual, absolute activity, inherited arithmetic screen, and all screened shell crossings on the contiguous common segment containing the collective root (count and nearest crossing reported). The closest shell root is descriptive, not a proof of uniqueness. For widths 4–8, compare the outer window to the inner window of width two less; both roots must lie on one contiguous segment of the outer support. No gaps are bridged. A root is the linear interpolation of opposite screened signs, potentially with unresolved samples between them. The inherited arithmetic screen is not a bound on original solver error.

Let S be the sum of all unit terms, I the interior sum and P the sum of the two outer terms. At the inner root q_i, estimate the shift as -S(q_i)/S'(q_i), and separately -P(q_i)/S'(q_i). Slope is the secant of the unit interval containing q_i, chosen without using the outer root. Interpolation is piecewise linear on the actual common support, so I(q_i) may differ slightly from zero if its parent bracket spans unresolved samples. If the two roots lie in the same interval, agreement with the first estimate is a piecewise-linear identity, not independent predictive evidence. The flag `same_interpolation_segment` records that case.

## Tolerance models
For independent relative weights bounded by delta, the perturbation radius of the total at a sample is delta times A. Four choices of A are tested:
- `all_units`: sum of absolute individual terms;
- `outer_units_only`: sum of absolute outer terms, inner terms unchanged;
- `outer_pair_coherent`: absolute sum of outer terms, one shared weight, inner unchanged;
- `inner_outer_coherent`: absolute inner sum plus absolute outer sum, two independent group weights.

These are algebraic sensitivity models. For each delta in {0,.001,.01,.05,.1,.2,.5}, seek nearest negative and positive sampled endpoints on either side of the original collective root with strict signs for all allowed perturbations. Inflate the entire arithmetic screen by (1+delta), a conservative convention even for unchanged terms. A bracket only establishes sampled signs; it neither proves continuous physical existence nor uniqueness nor bounds all possible roots. The nearest endpoints may be different for different models. For prescribed radii .1,.5,1,2,5,10 Q, report the supremum of permissible budgets, capped at 1, using strict endpoint inequalities (an equality at the reported supremum need not pass). Missing means no resolved sampled bracket, not zero physical tolerance. Radius comparisons are relative to the original outer root, not the inner root.

Kappa A=1/6 and both autonomous rules are evaluated only after selection, at lower, center and upper coordinates, with implied reference anchor. No anchor is privileged; no kappa is fitted. The scope is the same connected component as v3/v5.

## Run
```
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash scripts/run_on_server.sh \
  --parent-v3 /path/to/population_geometry_v3 \
  --parent-v5 /path/to/population_geometry_v5 \
  --out-dir /path/to/population_geometry_v6
```
Use an empty output directory. `--self-test` runs synthetic tests only, `--no-plots` skips HTML generation. Tested locally with Python 3.13.5, numpy 2.3.5, pandas 2.2.3; Python 3.6 not tested. No server execution has been performed by the author. All 615 v5 roots and term vectors replayed exactly on the supplied data. See preflight logs and tables. The smoke log reflects the complete local diagnostic with plots enabled.

## Outputs
`nested_shifts.csv`: signed shifts, activities, shell residual/screen, slope and replay-independent local approximation diagnostics. `shells_at_roots.csv`: local shell residuals and nearest local crossing. `weight_envelopes.csv`: robust sampled brackets. `radius_tolerances.csv`: sampled budget suprema. `v5_replay.csv`: exact parent replay. `kappa_postselection.csv`: neutral reference comparisons. `nested_profiles.csv.gz`: unit-step three-point inner/outer/total profiles. `nested_shift.html`, `center12_balance.html`: optional interactive diagnostic plots. `run_report.json`, `output_sha256.txt`: genealogy, limitations and output integrity. Source manifest covers the script, launcher, README, requirements and retained preflight artifacts. Full preflight CSVs can be regenerated from the parents.
