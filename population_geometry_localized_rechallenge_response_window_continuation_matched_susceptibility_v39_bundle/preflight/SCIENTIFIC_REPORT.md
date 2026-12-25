# Population Geometry v39 — Scientific report
Scope: smoke; classification: NUMERICAL_DIAGNOSTIC_ONLY

## Localized response and window refinement
- recent_scans: 160
- recent_hits: 123
- recent_multiple_windows: 0
- recent_new_hits_vs_parent: 8
- recent_nonmonotone: 95

## Paired susceptibility (separate control strata; repeated observations)
| Alpha | h/r | t | Witness | Sign | Class | ΔW | Valid pairs | Recent hits | Control hits |
|---|---|---|---|---|---|---|---:|---:|---:|
| 1.0 | 1/1 | 0.65 | root_boundary_locked__interior_redistribution_strong | -1 | never | 0 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.65 | root_boundary_locked__interior_redistribution_strong | -1 | never | 1 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.65 | root_boundary_locked__interior_redistribution_strong | -1 | older_loss | 0 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.65 | root_boundary_locked__interior_redistribution_strong | -1 | older_loss | 1 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.675 | root_boundary_locked__interior_redistribution_strong | -1 | never | 0 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.675 | root_boundary_locked__interior_redistribution_strong | -1 | never | 1 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.675 | root_boundary_locked__interior_redistribution_strong | -1 | older_loss | 0 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.675 | root_boundary_locked__interior_redistribution_strong | -1 | older_loss | 1 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.7 | root_boundary_locked__interior_redistribution_strong | -1 | never | 0 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.7 | root_boundary_locked__interior_redistribution_strong | -1 | never | 1 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.7 | root_boundary_locked__interior_redistribution_strong | -1 | older_loss | 0 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.7 | root_boundary_locked__interior_redistribution_strong | -1 | older_loss | 1 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.65 | root_boundary_locked__interior_redistribution_strong | 1 | never | 0 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.65 | root_boundary_locked__interior_redistribution_strong | 1 | never | 1 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.65 | root_boundary_locked__interior_redistribution_strong | 1 | older_loss | 0 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.65 | root_boundary_locked__interior_redistribution_strong | 1 | older_loss | 1 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.675 | root_boundary_locked__interior_redistribution_strong | 1 | never | 0 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.675 | root_boundary_locked__interior_redistribution_strong | 1 | never | 1 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.675 | root_boundary_locked__interior_redistribution_strong | 1 | older_loss | 0 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.675 | root_boundary_locked__interior_redistribution_strong | 1 | older_loss | 1 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.7 | root_boundary_locked__interior_redistribution_strong | 1 | never | 0 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.7 | root_boundary_locked__interior_redistribution_strong | 1 | never | 1 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.7 | root_boundary_locked__interior_redistribution_strong | 1 | older_loss | 0 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.7 | root_boundary_locked__interior_redistribution_strong | 1 | older_loss | 1 | 0 | 0 | 0 |

## Limitations
- Static geometry only: t is a sampled homotopy parameter, not physical time or history. Perturbing energy changes graph metric even with alpha fixed.
- Structural support includes any nonzero dependency in the full stencil; cancellation can make actual response zero. Global spectral reference can affect other squares.
- Pilot matching is outcome-proximal and conditional on no crossing at either sign of the pilot; it is not causal or proof of scar. Same-W and adjacent-W are separate overlapping analyses; older-loss is not a virgin control.
- Positive windows consist of consecutive sampled hits. No continuous threshold or topology certificate; narrower unresolved windows may exist. Invalid support is not a negative result.
- No common support or zero paired responses does not establish equality. Greedy matching, repeated observations and residual confounding prevent independent statistical inference.
- No physical relaxation time or solver-admissibility inferred; original h1 boundary lock only.

## Derived window attribution
Derived by scripts/summarize_v39_windows.py from response_sequences.csv. Recent scans only.
| First loss status | Count | Sign bracket still detected |
|---|---:|---:|
| incoherent_eigenline | 95 | 95 |

A sign bracket under incoherent eigenline is not reliable geometric zero evidence. Status codes identify the first failing procedural gate.

| Amplitude | Ridge count | Sign bracket count |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1e-09 | 0 | 0 |
| 3e-09 | 0 | 0 |
| 1e-08 | 25 | 25 |
| 1.5e-08 | 32 | 32 |
| 2e-08 | 50 | 50 |
| 2.5e-08 | 56 | 56 |
| 3e-08 | 68 | 68 |
| 4.75e-08 | 87 | 89 |
| 6.5e-08 | 94 | 103 |
| 8.25e-08 | 88 | 111 |
| 1e-07 | 84 | 113 |
| 1.5e-07 | 68 | 122 |
| 2e-07 | 61 | 127 |
| 2.5e-07 | 61 | 130 |
| 3e-07 | 53 | 130 |
| 4.75e-07 | 40 | 130 |
| 6.5e-07 | 38 | 131 |
| 8.25e-07 | 32 | 132 |
| 1e-06 | 28 | 132 |
