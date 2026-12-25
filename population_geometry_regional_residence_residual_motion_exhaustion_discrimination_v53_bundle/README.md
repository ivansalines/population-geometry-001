# Population Geometry v53 — Regional Residence & Residual Motion Exhaustion Discrimination Audit

## Scientific purpose
Distinguish remaining inside a convergence tolerance region from exhaustion of numerical activity. The two W4 trajectories (Q216 and Q1269) have nearly equal terminal force but different adaptive phases and sampled spectral debts in v52. This audit asks whether extended residence coexists with activity, whether apparent net cancellation hides turnover, and whether terminal activity is low relative to duration-matched observed historical windows. This is a retrospective audit of accepted-step ledgers, not a physical field-motion certificate or a continuation of the solver.

## Inputs and provenance
`inputs/parent_v52_compact.zip` is the exact compact v52 sendback (SHA-256 pinned in source), including v52 derived outputs, scripts, output manifest and reference lineage to the full v51/v43a archives. The compact manifest and v52 output manifest are checked; the omitted nested archives are NOT independently reauthenticated in v53. No external file is required for this audit. Preserve the full v51/v43a archives separately if independent reconstruction of v52 is required. The 515 eigenvalues and terminal debts are extracted from v52, and the per-step reflected recurrence is recomputed against the archived counts, sums, maxima and terminal mode values. No solver integration occurs.

## Method
1. Region: F <= c * 5e-8 and relE < 1e-11, c=1,2,5,10,100. Primary membership requires both pre- and post-update F below threshold, with post-update relE. Pre-only (original stopping observation) and post-only controls expose endpoint ambiguity. Accepted updates are indexed from 1. Maximal consecutive eligible updates form residence episodes. Duration is sum of actual accepted dt; rejected trials are excluded. This tests tolerance-region residence, not containment in a geometric neighborhood of the full field. The initial state is not a recorded update. Terminal episodes are right-censored by the solver stop.
2. Numerical activity: sum dt*F_pre and its time-normalized value; sum |relE| and its time-normalized value. F is the residual of the constrained numerical flow. dt*F is an activity proxy, not measured field displacement (the update and charge renormalization are not reconstructed). Relative-energy activity is a sum of per-update relative changes, not signed energy dissipation or physical work.
3. Sampled spectral activity: B[k,lambda] = max(0,B[k-1,lambda]+log|1-lambda*dt[k]|), B[0]=0, exact zero factor resets B. Positive B>1e-9. Sum positive and negative increments separately across all 515 modes, compute L1 turnover, signed net change, |net|/turnover, zero-to-positive openings and positive-to-zero closures. An opening may be an initial opening or a reopening. Count zero-debt snapshots, not permanent closure. Each measure includes the update into the first recorded state of the episode/window; for pre-only and post-only this may span a boundary. Both-endpoint force membership does not establish substep membership. Debt is a dimensionless frozen diffusion surrogate, not a measured physical perturbation.
4. Exposure matching: for strict endpoint bands, compare terminal suffix windows of 1/4/8/10/50/200/1000 accepted steps or 0.001/0.002/0.005/0.01/0.05/0.1/0.25/1.0 numerical time to earlier non-overlapping windows of the same target within eligible episodes. Time windows contain at least the target duration and overshoot by at most one accepted update. Retain actual duration. Historical windows cannot overlap their corresponding terminal window, but can overlap between different target sizes. Separate earlier episodes and earlier parts of the terminal episode. Select at most 256 candidate windows per earlier/same-episode stratum by evenly spaced chronological ranks, independent of activity; retain total candidate support. Report sampled quantiles and descriptive empirical ranks; no independent-sample inference. When a terminal window does not fit, mark unavailable, never extrapolate. Cross-Q comparisons are descriptive; no adaptive phase or configuration causal isolation.
5. Terminal occupancy windows ignore continuous membership for selection and measure the fractions of steps and numerical time inside, entries/exits, and within-region debt turnover. This separates interrupted residence from uninterrupted residence.
6. The test does not declare exhaustion from a chosen numerical cutoff. Inspect activity rates versus residence time, openings and closures, and terminal/historical rate contrasts. A positive spectral variation within residence establishes activity of that surrogate only. To establish actual field movement, a later instrumented replay must record accepted constrained field differences (after renormalization), a stated field metric, and directional increments, with a genuine continuation beyond the nominal stop. No such data are asserted here.

## Execution
From the directory containing the extracted bundle:
```bash
B=population_geometry_regional_residence_residual_motion_exhaustion_discrimination_v53_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" --out-dir population_geometry_v53 2>&1 | tee population_geometry_v53.log
(cd population_geometry_v53 && sha256sum -c output_sha256.txt)
zip -q -r "${B%_bundle}_sendback.zip" population_geometry_v53 population_geometry_v53.log "$B" -x "$B/inputs/*"
```
Use an empty output directory. The compact sendback omits the already archived 16 MB input; preserve that input separately under `inputs/parent_v52_compact.zip` to reproduce. No nested sendback duplication. Python 3.10+ and requirements listed in requirements.txt; recommended server Python 3.13.

## Outputs
- `residence_episodes.csv`: all contiguous episodes for three endpoint conventions and five thresholds, including censoring, force and energy activity, debt turnover and adaptive cycle transitions.
- `residence_summary.csv`: per-Q/threshold/endpoint counts, exposure, terminal duration and residual activity.
- `step_activity.csv.gz`: per accepted update, with force proxy and reconstructed spectral births/releases/turnover/transition counts. Join to v52 state_summary on Q,step.
- `residence_age.csv.gz`: strict endpoint membership only, episode index, age in steps and elapsed numerical time. Missing steps are outside the region.
- `matched_duration_windows.csv`: matched exposure terminal and earlier disjoint windows, actual durations and activity metrics. `terminal_unavailable` rows have no measures.
- `terminal_occupancy_windows.csv`: terminal fixed-exposure windows even if interrupted, occupancy and within-region spectral variation.
- `window_comparison.csv`: terminal values and historical median, p05, p95, empirical rank with support; separate all/prior episodes/same episode.
- `residence_activity.png`: force, sampled spectral turnover and positive modes near termination, plus residence-duration sensitivity.
- `run_report.json`, `scientific_summary.json`, `SCIENTIFIC_REPORT.md`, `csv_dictionary.json`, `output_sha256.txt`: authentication, parameters, structured key results, interpretation, schema, output integrity.

## Scope and limitations
Only two retrospectively selected trajectories; no generalization to the full population. No direct field norm or spatial geometry, no rejected-step path, no physical time, no new integration, no solver continuation, and no physical exhaustion certificate. The v52 compact data are authenticated against their available manifests, not the omitted full genealogy. Exact matching by duration target is not exact matching by adaptive phase. No thresholds are optimized against observed debt outcomes.
