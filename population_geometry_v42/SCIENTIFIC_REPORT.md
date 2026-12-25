# Population Geometry v42

{
  "classification": "NUMERICAL_DIAGNOSTIC_ONLY",
  "source_points_sha256": "cf54b1a1880289f570f975b52c67b2456f83eddaf35d2de7f519ae95f698212f",
  "parent_v41_manifest_sha256": "b3d42d9b3103493af067441724fab7ce1871b0fe4dcb8f71c6f0e16ac49af383",
  "parent_v41_verified_files": 10,
  "rows": 144000,
  "types": {
    "Stiffness": 128783,
    "Converged": 15217
  },
  "converged_intervals": 159,
  "intervals_ge_100": 16,
  "mirror_pairs": 7551,
  "exact_ledger_rows_under_attested_contract": 0,
  "ledger_sha256": null,
  "clock_status": "NO_ACCEPTED_STEP_HISTORY",
  "v41_cell_join": true,
  "limitations": [
    "Step and dt semantics need original solver source; dt is reported, not assumed mean. Step*dt is a proxy only. No unconditional bounds on accumulated time from terminal records.",
    "Low/high Q sides are spatial labels, not physical ingress/egress in time.",
    "Stiffness is termination, not equilibrium or necessarily right-censoring.",
    "No force decay rate from a single terminal residual.",
    "v41 cell anchor joins are descriptive, repeated samples aggregated; baseline clock is not perturbed response clock.",
    "No physical relaxation time, causal scar or dynamical admissibility."
  ]
}

Read flank_summary.csv for mirrored Q-side comparisons and neighbor_summary.csv for local counter/proxy reversals. No accumulated clock is inferred without a complete ledger.
