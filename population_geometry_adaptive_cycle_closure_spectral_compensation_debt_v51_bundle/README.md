# Population Geometry v51 — Adaptive Cycle Closure & Spectral Compensation Debt Audit

## Rationale
v50 established finite-horizon growth and later attenuation for frozen pure-diffusion eigenmodes driven by the recorded accepted dt sequence. v51 asks whether successive rejection cycles close previously accumulated amplification, who supplies the reduction, and whether a terminal or inter-cycle positive residual remains. The diagnostic is a reflected log gain, not a physical energy, an actual modal amplitude, or a memory state.

## Inputs and provenance
- `inputs/parent_v50_sendback.zip`: full v50 source/output genealogy, including earlier nested archives. Source and output manifests are checked; the v50 spectral table defines the sample and provides an independent maximum-interval replay.
- `inputs/reference_v43a_sendback.zip`: exact duplicate of the reference nested within v49 in v50. SHA-256 identity is verified before reading. Both v43a manifests and the individual compressed ledger hashes are checked. The initial row and rejected attempts do not advance the accepted-step clock. The script verifies contiguous attempt indices, completeness, backtrack multiplicity and halving for each event.
- The two complete numerical trajectories are W4 Q216 and W4 Q1269. These are replay ledgers, not independently measured W1/W2 bottleneck fields. No solver module is imported or executed; no NFS reads are necessary.

## Mathematical protocol
For a fixed diffusion eigenvalue lambda >= 0, g_k=abs(1-lambda*dt_k), ell_k=log(g_k), B_0=0, B_k=max(0,B_{k-1}+ell_k). An exact zero factor resets B to zero; subsequently B measures fresh growth. Log gains are natural logarithms. A running minimum of the cumulative sum evaluates the recurrence on nonzero segments. Maximum B must agree with the parent maximum interval log gain. A closure is classified at B<=1e-9, not by modifying the recurrence itself. Positive episodes start after an update when B exceeds this threshold. Actual increments A=max(B_k-B_{k-1},0) and payments P=max(B_{k-1}-B_k,0) obey B_end=B_start+sum(A)-sum(P); no payment can exceed outstanding debt. These are diagnostic identities, not physical conservation laws.

A rejection event groups all rejected trials before the same accepted update. Its cycle starts with that accepted update and ends just before the next rejection-associated accepted update, or at the last accepted update. The initial prefix is excluded from cycle rows but retained in global debt and phase accounting. A positive debt before the event is closed if B first returns below threshold within that cycle. Closure latency includes the first accepted update after rejection. Unclosed last cycles are right-censored; previously closed cycles may incur new debt before termination. The next cycle starting with positive debt is not necessarily inheritance: report closure followed by new debt separately. Force maxima are sampled pre-update norms from the previous event-associated accepted step (or the start) through the current event-associated accepted step, inclusive; shared boundary observations may recur. Negative offsets place the peak before the current event. D uses the actual accepted energy loss divided by Q*force_pre^2*dt. D<0.5 is a descriptive historical overlay.

Payment attribution uses disjoint step classes: first accepted update after rejection (priority), other updates whose dt equals its predecessor, other increases, other decreases. The first update is assigned to hold. A held dt is not necessarily the immediately reduced dt: it may follow a later increase. A rejected trial itself changes no field and pays no debt. The hypothetical first-factor substitution replaces only the first accepted dt by the first rejected dt within that cycle, with all subsequent factors unchanged; it does not replay feedback or claim that the rejected update could be accepted. Closure latencies are compared only where observed. Exact zero factors and neutral mode are covered by synthetic tests.

## Execution
Requirements: Python >=3.9, numpy, pandas, matplotlib. Tested locally with the versions in ENVIRONMENT.txt. Use a fresh output directory to avoid unrelated files in the manifest.

```bash
B=population_geometry_adaptive_cycle_closure_spectral_compensation_debt_v51_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" --full --out-dir population_geometry_v51 2>&1 | tee population_geometry_v51.log
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v51 population_geometry_v51.log "$B"
```

Without `--full`, 21 modes (19 evenly indexed parent samples plus named extremes, deduplicated) are used. Full mode uses the 515 v50 sampled positions; not all 160000 eigenvalues. Cycle CSV is streamed in concatenated gzip members (standard gzip readers support them) to avoid holding full rows in memory. All source and bundled preflight files are checked by `SOURCE_SHA256.txt`; each output directory contains its own manifest. The local preflight is complete, the full scan is not locally executed.

## Outputs
- `mode_summary.csv`: per Q and mode global maximum, accumulation, closure counts and timing, terminal debt and low-D association. Distinguish complete cycles from censored terminal observations.
- `cycle_debt.csv.gz`: per Q, lambda and event cycle; actual accounting, latency, force alignment, and first-factor counterfactual. Empty latency means not observed or no starting debt; not zero latency.
- `named_debt_episodes.csv`: contiguous positive-debt episodes for the named axial, radial, and joint extreme modes. Closure step and censor status disambiguate unresolved episodes; positive time excludes the closing update.
- `payment_by_phase.csv`: mutually exclusive step classes and their aggregate contributions across the entire accepted ledger, including the prefix before first rejection.
- `cycle_compensation_geometry.png`: early joint-mode debt, maximum debt vs sampled lambda, closure latency, payment shares.
- `run_report.json`, `scientific_summary.json`: provenance, scan size, joint-mode metrics and limitations.
- `SCIENTIFIC_REPORT.md`, `csv_dictionary.json`, `output_sha256.txt`: interpretive summary, complete column definitions and hash manifest.

## Limits
Frozen pure-diffusion scalar factors omit actual spatial fields, nonlinear tangent, floor, constraint dynamics, and feedback. A positive diagnostic debt at termination does not contradict convergence of the actual field. No causal inference or physical clock; the two ledgers share the early dt schedule, and rejection cycles and spectral samples are dependent. Maximum over sampled modes is not an all-mode certificate. The first-factor intervention is hypothetical and deliberately retains the recorded subsequent steps.
