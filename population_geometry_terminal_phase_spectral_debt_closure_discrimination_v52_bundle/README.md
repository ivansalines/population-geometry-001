# Population Geometry v52 — Terminal Phase & Spectral Debt Closure Discrimination Audit

## Purpose
Distinguish terminal phase and force from configuration-specific spectral posture in the two complete W4 accepted-step ledgers (Q216 and Q1269). This is a frozen scalar diffusion surrogate, not a reconstruction of spatial fields or a physical gate. No solver is imported or run.

## Reproduction
From the directory containing this extracted bundle:
```bash
B=population_geometry_terminal_phase_spectral_debt_closure_discrimination_v52_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" --out-dir population_geometry_v52 2>&1 | tee population_geometry_v52.log
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v52 population_geometry_v52.log "$B"
```
The full 515-mode sample from v51 is the default. `--horizon 200` is the default suffix length. The archived full v51 sendback provides both source and output manifests and the exact embedded v43a reference; both are authenticated. Source archives preserve the executable genealogy.

## Method and conventions
Accepted updates are indexed from 1. For each eigenvalue lambda, B_k = max(0,B_(k-1)+ln|1-lambda dt_k|), starting at zero; exact zero factors reset debt. Positive means B>1e-9. A rejection cycle begins at the first accepted step following one or more rejected attempts and ends before the next such accepted step. Rejected trials are not multiplied into the recurrence. Age and hold age include the current update; hold age resets on a change of actual accepted dt. dt ratio is current dt divided by first dt of the cycle. Matched sections exclude the prefix before first rejection and the final right-censored cycle. Phase exact = equal age, hold age and dt ratio (relative tolerance 1e-10); dt matches within factor 1.05; force uses pre-update value within factor 2/10/100. Compare within and across Q. No independent-sample inference; no extrapolation across empty support.

Suffix controls use up to 32 exact-phase/dt matched sections per target/source Q, ranked by absolute log dt discrepancy, then absolute log force discrepancy, then step index. Apply subsequent recorded accepted dt to the terminal debt vector, for 200 steps maximum. Distinguish each initially positive mode having closed once from simultaneous closure of all sampled modes. These are frozen schedule counterfactuals, not admissible solver restarts. Relaxed stopping thresholds retain relE <1e-11 and vary force threshold by factors 1/2/5/10/100. Pre-update F is paired with post-update debt and energy; no alternate stopping trajectory is inferred.

## Files
- inputs/parent_v51_sendback.zip: exact parent archive including v43a reference and nested executable genealogy.
- scripts/inspect_population_geometry_v52.py: authentication, self-test, replay, matching, suffix controls, CSVs and figure.
- scripts/finalize_v52.py: structured scientific summary, report and output manifest.
- scripts/run_on_server.sh: strict source/output hash checks and reproduction.
- csv_dictionary.json: every CSV field, key, meaning, conventions and missing values.
- preflight/: locally executed full 515-mode derived analysis, not a solver run.
- terminal_states.csv and terminal_spectrum.csv: terminal phase, force and debt vector.
- cohort_summary.csv and matched_sections.csv: support and quantiles for matched sections.
- state_summary.csv.gz: every accepted state with scalar summary of 515 modes, preserving the support for later matching.
- suffix_controls.csv: frozen schedule closure tests and censoring.
- stop_threshold_controls.csv: observed threshold eligibility.
- terminal_phase_geometry.png: diagnostic plots.
- run_report.json: authentication and row counts; scientific_summary.json: detailed findings; SCIENTIFIC_REPORT.md: readable summary; output_sha256.txt: hash manifest.

## Limitations
Two dependent trajectories, retrospective choice of terminal phases, sparse phase/force matches for Q1269. Eigenvalue sample not an all-mode certificate. Debt is not physical energy or a measured perturbation. No actual continuation after convergence, no causal claim, no new integration. The terminal spectral comparison cannot separate configuration and phase causally with this support.
