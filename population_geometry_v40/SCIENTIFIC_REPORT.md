# Population Geometry v40 — Scientific report

Scope: full; NUMERICAL_DIAGNOSTIC_ONLY

## Native replay and compatibility
- native_samples: 107960
- native_incoherent_bracket_samples: 14906
- common_frame_recovered_at_half: 0
- edge_cycle_recovered_at_half: 39
- negative_cycle_samples: 203
- ambient_recovered_at_quarter: 4166
- common_frame_recovered_at_quarter: 4166
- edge_cycle_recovered_at_quarter: 4209
- median_ambient_coherence: 0.13626257053039284
- median_common_frame_coherence: 0.13620482022980152
- median_edge_cycle_coherence: 0.13756484727519397
- median_max_normal_turn_deg: 1.5229607258864892
- median_abs_loop_holonomy_rad: 1.5548565061988825e-05

## Grouped results
See group_summary.csv (same frozen v39 selection, repeated observations).

## Limits
- Minimal normal rotations are discrete transport approximations, not certified Levi-Civita convergence. Common frame uses direct anchor path; edge cycle uses consecutive edge rotations, with sign-frustration rejection. Different gates have different meanings.
- Only the v39 selected squares are replayed; no global feature continuation or continuous amplitude certificate. Invalid support is not closure.
- L2 matching is on the 272 raw energy coordinates, not physical work or kinetic norm; scale factors rational approximations. Witness comparison uses the intersection of selected cells and same sign; it does not imply a common physical forcing.
- Static t is not time; no scar, solver admissibility, or physical relaxation inferred. h1 boundary lock only.
