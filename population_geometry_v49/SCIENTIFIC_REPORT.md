# Spectral amplification and adaptive acceptance

- classification: STATIC_NUMERICAL_DIAGNOSTIC_ONLY
- scope: isolated paired and tangent trials; historical scalar ledger overlay; no integration
- v48_source_verified: 18
- v48_output_verified: 8
- v43a_source_verified: 63
- v43a_output_verified: 13
- v48_manifest_sha256: bcaaa081012cb12340944a90cc2ae2e5aa6c031a6ea1e5e5e2cd7a80fefd2fa8
- v43a_manifest_sha256: 08da6d7b9bcf2eae1a9ecb7acb3d4f5ea3e9d35d5e3f9f0fad3631f1a1d38241
- solver_sha256: 8cf16e62cbfb6049fb72e985df4ca556ffa3b4ab6696fca2724b47ef35e36d28
- full: True
- trial_rows: 3000
- parent_replayed: 2400
- triple: 95
- triple_both_diag: 95
- tangent_checks: 120
- mask_change_checks: 0
- max_fd_error_fixed_mask: 5.92837054633654e-09
- max_Q_relative_error: 7.204489082485173e-16
- historical_accepted: 291292
- historical_rejected: 1520

## Limitations
- Pure diffusion spectral thresholds exclude potential, constraint and floor; they are not stability thresholds of the complete nonlinear update.
- Paired gain compares two independent hypothetical single trials at equal dt, not an accepted trajectory; tangent gain is the directional derivative at the smooth Gaussian base, not an operator norm.
- Energy acceptance compares actual direct energy; floor is nonsmooth and finite differences can straddle mask changes.
- Ledger overlay uses scalar dt and force only; no spatial fields, no historical spectral attribution or causal inference.
- No physical time or proof of a bottleneck mechanism.
