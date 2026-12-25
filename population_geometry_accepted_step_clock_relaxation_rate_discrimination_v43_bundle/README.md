# Population Geometry v43 — Accepted-Step Clock & Relaxation-Rate Discrimination Audit

## Research question and scope
Ivan's hypothesis: «più il numero di step è elevato più è veloce». Distinguish attempted iterations, accepted updates, accumulated numerical flow time, force decay rate, and wall time. The v42 archive has no accepted-step history. The original population solver has not been recovered or inspected. This bundle therefore contains an executable authenticated selection audit and an opt-in recorder plus ledger analyzer, **not an instrumented original solver or a new population relaxation result**. Do not equate spatial low/high-Q flanks with temporal entry/exit. Do not infer physical soliton time from a gradient-flow or other algorithmic clock.

## Provenance and selection
Pin the v42 output manifest (SHA256 e2d0ad7d1e8073cdad555f4454487e43aa18112d2e265b5cbc606aca42bd5616) and verify all 13 files; require the archived v1 source SHA from v42. Select one pair nearest the median log terminal-product ratio in each winding and each prespecified stratum (inversion, concordant, opposite order), using only contiguous converged intervals of length >=100. Add historical W4 Q216/Q1269 example if not selected. This is a deliberately stratified diagnostic, not representative sampling. All 66 selected cases are original converged records. Historical Python scripts v1 and v27–v42 are preserved as executable genealogy but not rerun here. `preflight/` contains actual selection-only run and synthetic recorder tests; no actual solver trajectories.

## Run selection (no solver required)
```bash
B=population_geometry_accepted_step_clock_relaxation_rate_discrimination_v43_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
 --parent-v42 population_geometry_v42 --out-dir population_geometry_v43 \
 2>&1 | tee population_geometry_v43.log
```
The parent may also be the original v42 sendback ZIP. Choose a new empty output directory. `selected_pairs.csv` and `selected_cases.csv` are the run list; start with the historical example, then selected inversion/concordant controls. No integration is launched by this command.

## Integration contract — inspect original solver first
Identify the source that actually generated the archived records, its exact initial states or initialization rule, tolerances, solver version, dependency versions, update and acceptance policy, terminal counter convention, dt reporting convention, and stopping predicates. Save the original source unmodified. Inspect the accepted-update branch and any rejection/rollback paths before adding instrumentation. Record actual update size *before* adaptation; never substitute the proposed next step, nor wall-clock elapsed time. The recorder is not an automatic patch. Recompute the same force observable on the accepted state only if equivalent to the original convention and without modifying the solver; do not silently substitute pre-step force for post-step force. If this contract is incompatible with the solver (e.g. multiple substeps, a different counter, no time-like step), revise the adapter after review. The metadata solver_source should identify the actual executed instrumented source; preserve original and patch separately. Retain the source and protocol/initial-state files in the server genealogy. Use one protocol file describing common algorithm settings and initialization policy, excluding case-specific W/Q; individual realized initial states are separately hashed. Hash agreement only checks files against operator declarations, not correctness of the claimed protocol. Do not claim identical historical replay merely from endpoint agreement.

Example insertion pattern (pseudocode; variables are placeholders, not actual solver API):
```python
from accepted_step_recorder import AcceptedStepRecorder
rec = AcceptedStepRecorder('v43_ledgers', n, Q, solver_source=executed_source,
    protocol_file=common_protocol_file, initial_state_file=initial_state_file,
    force_initial=initial_force, energy_initial=initial_energy, force_gate=original_force_gate)
# In the real solver's attempted-update loop, after acceptance/rejection is known:
#   accepted: rec.record(accepted=True, dt_used=actual_used_dt,
#                        force_norm=retained_force, energy=retained_energy)
#   rejected: rec.record(accepted=False, dt_used=attempted_dt)
# At genuine termination:
rec.finish(terminal_type=terminal_type, terminal_step=reported_step,
    terminal_dt_reported=reported_dt, terminal_force=reported_force,
    terminal_energy=reported_energy, step_semantics='attempt_count')
```
Use `accepted_count` or `other` only if source confirms the counter convention. One row per attempt; initial row index 0, accepted 0 and dt 0. For rejected attempts record retained state, not failed trial. Recorder writes a partial compressed ledger until finish; incomplete runs are not silently accepted. `W<n>_Q<Q>.csv.gz` and `.json` files are required for each case. The metadata contains SHA256 hashes of ledger, executed source, protocol and initial state, declared completeness, counts, terminal values, gate and dt semantics. For truly independent provenance retain and review those hashed source files as well. If the printed historical terminal force/energy use a different evaluation time, the analyzer deliberately fails the terminal diagnostic check; revise only after source review. No physical admissibility inferred from a force gate.

## Analyze completed ledgers
```bash
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
 --parent-v42 population_geometry_v42 --ledger-dir v43_ledgers \
 --solver-source /actual/path/to/executed_solver.py --out-dir population_geometry_v43_clock \
 2>&1 | tee population_geometry_v43_clock.log
```
Run only after the actual solver has been instrumented. The analyzer validates consecutive indices, counts, acceptance flags, retained-state diagnostics, finite values, ledger hash and executed source hash. Terminal agreement uses exact class and Step, relative tolerance 5e-6 and absolute 5e-12 for printed dt/force/E (screening only, not identity). Same protocol digest and matched endpoints required for pair ratios. `T_termination = sum(accepted dt)`, `T_equilibrium` only for declared Converged. Force first sampled and sustained-to-stop crossings at 10%, 1%, 0.1% of initial force and the declared absolute gate; the latter is NOT full admissibility. For positive force intervals, interpolate log-force to 101 uniformly spaced numerical-time positions and compute negative secant and fitted slope on quarters and final half of the clock. Negative rates are retained; zero force invalidates log rates in contributing intervals. No interpolation across unknown attempts. Rates are numerical diagnostics, not a physical eigenvalue or causal claim. Stiffness is termination, not equilibrium. Pair identity T ratio = accepted-count ratio × mean accepted-dt ratio. No actual inversion inferred from terminal product alone.

## Sendback
```bash
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v43 population_geometry_v43.log "$B"
```
For the ledger phase send the `population_geometry_v43_clock` directory, its log, bundle and the original/executed solver sources, protocol/initial state provenance and ledgers (or separate archive if large). `csv_dictionary.json` documents output keys and conventions; blank values are not zero. `run_report.json` reports scope and valid/comparable counts. Classification remains NUMERICAL_DIAGNOSTIC_ONLY. No causal scar, physical relaxation time or new soliton trajectory is established.
