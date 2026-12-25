# Population Geometry v40 — Scientific report

Scope: smoke; NUMERICAL_DIAGNOSTIC_ONLY

## Native replay and compatibility
- native_samples: 3200
- native_incoherent_bracket_samples: 407
- common_frame_recovered_at_half: 0
- edge_cycle_recovered_at_half: 4
- negative_cycle_samples: 0
- ambient_recovered_at_quarter: 147
- common_frame_recovered_at_quarter: 147
- edge_cycle_recovered_at_quarter: 153
- median_ambient_coherence: 0.18558130183591004
- median_common_frame_coherence: 0.18558138203488783
- median_edge_cycle_coherence: 0.18939592278324058
- median_max_normal_turn_deg: 1.6574930996397685
- median_abs_loop_holonomy_rad: 1.6082931868138785e-05

## Grouped results
See group_summary.csv (same frozen v39 selection, repeated observations).

## Limits
- Minimal normal rotations are discrete transport approximations, not certified Levi-Civita convergence. Common frame uses direct anchor path; edge cycle uses consecutive edge rotations, with sign-frustration rejection. Different gates have different meanings.
- Only the v39 selected squares are replayed; no global feature continuation or continuous amplitude certificate. Invalid support is not closure.
- L2 matching is on the 272 raw energy coordinates, not physical work or kinetic norm; scale factors rational approximations. Witness comparison uses the intersection of selected cells and same sign; it does not imply a common physical forcing.
- Static t is not time; no scar, solver admissibility, or physical relaxation inferred. h1 boundary lock only.

## Archived preflight: matched witness comparison
Same selected cell and sign, ambient gate 0.5.

| Mode | Common scans | Strong hits | Weak hits | Strong final hits | Weak final hits |
|---|---:|---:|---:|---:|---:|
| matched_l2 | 80 | 65 | 61 | 14 | 58 |
| native | 80 | 65 | 74 | 14 | 49 |

Source: witness_pair_comparison.csv. No physical work normalization or causal claim.
