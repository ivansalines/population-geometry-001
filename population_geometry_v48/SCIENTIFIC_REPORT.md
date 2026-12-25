# Static variational compatibility audit

- classification: STATIC_NUMERICAL_DIAGNOSTIC_ONLY
- scope: independent static fields and isolated trial updates; no integration
- parent_source_verified: 22
- parent_outputs_verified: 11
- parent_output_manifest_sha256: 2d5c6a0759b6cf0af819f63b538a1ea073089fe04ad7168ebea2ffe2e5519497
- solver_sha256: 8cf16e62cbfb6049fb72e985df4ca556ffa3b4ab6696fca2724b47ef35e36d28
- full: True
- trial_rows: 2520
- mode_rows: 21
- check_rows: 24
- max_closure_abs: 7.275957614183426e-12
- max_Q_rel_error: 6.579099405186111e-16
- max_fd_scaled_error: 7.258378009744604e-09
- accept_diag_reject_cons: 36
- accept_cons_reject_diag: 48

## Limitations
- Synthetic fields are not archived bottleneck states.
- No retrospective attribution of individual historical updates.
- Single trials do not establish dynamics or physical time.
- Signed defect terms can cancel; no percentage attribution from absolute values.
- Acceptance flags use original direct energy comparisons; near roundoff stable polynomial and direct signs may differ.
