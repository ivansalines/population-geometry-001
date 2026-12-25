# Population Geometry v42 — Relaxation-Time Reconstruction & Equilibrium Accessibility Geometry Audit

## Research question
Ivan's observation: «perché ho riguardato i due pennacchi di ingresso ed uscita .. ci ho messo i colpi dentro ed ho osservato la figura .... c'è un passaggio contro-intuitivo più il numero di step è elevato più è veloce». Test whether iteration count and accumulated numerical relaxation time can order two configurations differently. The archived population is not a time series. The low/high-Q flanks are operational spatial labels, not authenticated temporal entry/exit. Physical soliton relaxation and solver flow time are different concepts.

## Inputs and provenance
- Original v1 `points_all.csv.gz`, SHA256 pinned in source. All 144000 rows retained (15217 Converged, including 100 outside the 15117-point main component; 128783 Stiffness).
- v41 full output manifest pinned and all ten entries verified, including `scale_samples.csv`. The v41 report points to the same v1 source. Historical Python scripts v1 and v27–v41 are included as genealogy, not rerun here. The original soliton evolution solver and accepted-step histories were not available in the v1 archive. No assertion about its precise integrator, step counter convention, or dt reporting semantics is made.

## Methods
1. Preserve Step, dt, residual, energy and class; use Step*dt solely as a terminal-record proxy, not a reconstruction. A lower proxy for a larger Step is an observable reversal, not evidence that actual elapsed time decreased.
2. Define contiguous Converged intervals independently at each winding; retain all intervals, compare equal distances from Q endpoints, stratify by interval length >=1,100,500. Midpoint omitted for odd lengths. Same-type nearest-neighbor log differences separately along W and Q; never cross a missing point or a class boundary. Correlations are descriptive and not independent samples.
3. Join v41 spatial-order observations at halos 0/1 to nominal v1 lower-left anchors, aggregating perturbations before computing rank associations, retaining status, coverage and resolution strata. These are associations with nominal archived counters, not measurements of perturbed dynamics.
4. Optional complete attempt ledger. Under the explicit, independently verified contract that archived Step is the number of attempts indexed from 1, `T_rel = sum(dt_used for accepted updates)`. Reject missing/duplicate indices, unknown cases, invalid accept flags and invalid step sizes; distinguish accepted count from attempts. The optional schema is `Winding,Numberline_Q,attempt_index,accepted,dt_used`, where accepted is numeric 0/1. This is a proposed input schema, not a parser for an unidentified historical log. The ledger must refer to the identical archived run; verify solver version, initial condition, tolerances, counter convention and output identity before attesting. If the solver records a different counter convention, adapt the importer rather than falsely attesting. Stiffness clocks are time to termination, not time to equilibrium. No inference of force decay rates from final residuals. Do not equate algorithmic gradient-flow time with physical time.

## Run
From the directory containing the extracted parent outputs (or provide the sendback ZIP paths):

```bash
B=population_geometry_relaxation_time_reconstruction_equilibrium_accessibility_geometry_v42_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
 --parent-v1 population_geometry_v1 --parent-v41 population_geometry_v41 \
 --out-dir population_geometry_v42 2>&1 | tee population_geometry_v42.log
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v42 population_geometry_v42.log "$B"
```

Optional: append `--ledger /path/to/complete_attempt_ledger.csv --attest-attempt-index` only after verifying the contract. Choose a new empty output directory. No original solver rerun occurs. `--skip-v41-cell-join` omits the optional spatial-order association only; all v41 files are still authenticated. `--self-test` tests disconnected intervals, accepted-only accumulation and incomplete-ledger rejection. Python 3.9+ required; tested with Python 3.13.

## Results and limitations
`preflight/` contains the actual complete local static audit and its log (not a solver replay). The optional real ledger was unavailable. `clock_summary.csv` gives pooled and per-winding counters; `flank_summary.csv` gives mirrored distances; `mirrored_flanks.csv` gives individual comparisons; `neighbor_summary.csv` counts reversal of the observable terminal product; `v41_anchor_summary.csv` gives descriptive links with spatial orientation. `population_clock.csv.gz` and `neighbor_clock_edges.csv.gz` retain the underlying nominal records and edges. See `csv_dictionary.json`. All output hashes were computed at execution. The original v41 exact-root records are authenticated, not newly executed. Classification: NUMERICAL_DIAGNOSTIC_ONLY. No causal scar, physical relaxation time, or solver admissibility established.
