# Population Geometry v50 — Finite-Horizon Spectral Growth & Adaptive Compensation Audit

## Purpose and provenance
Follow v49 (isolated trial amplification) with a frozen, linear, pure diffusion surrogate driven by the exact historical accepted-step schedules from W4 Q216 and Q1269 (v43a). The full v49 sendback embeds v43a and the earlier genealogy. Both manifests and both ledger checksums are verified on every run. No solver is imported, no original state is advanced, and no NFS data are required. The source manifest authenticates this bundle, not an external historical run.

## Method
The weighted radial tridiagonal matrix and axial Neumann spectrum reproduce v49 at 400x400. The full set of 160000 eigenvalues (including multiplicities) is reconstructible as pairwise sums from diffusion_eigenvalues.npz. Sample nearest actual eigenvalues to 65 equally spaced spectral targets for preflight or 513 for full, plus the named axial, radial, and joint extrema. This is a finite spectral sampling, not an exhaustive search over every mode. A scalar mode of -L with eigenvalue lambda has gain |1-lambda dt| per accepted step. The log of its cumulative gain is summed over contiguous windows of 1,10,50,100,250,500,1000 accepted updates. Max contiguous gain is found using prefix minima, including an empty interval of gain one. Exact zero factors split intervals; windows containing zeros have log gain -inf. Numerical positivity threshold is 1e-10 in log units. Global mean is over the entire accepted sequence.

Order controls: original, reverse, mean constant dt, iid permutations and permutations of disjoint 50-step blocks (last block may be shorter). Three replicates preflight, eight full; seeded RNG 20261209+Q, paired across modes. The constant schedule preserves total numerical duration but not the marginal distribution. Other controls preserve the exact dt multiset; their global log gains must agree up to summation roundoff. Reversal also preserves all fixed horizon window gain distributions. Controls are not admissible solver trajectories. Block size is motivated by the original 50-accepted-step growth interval, not fitted to the data. Controls use 9 or 17 spectral targets plus named extrema and the sampled maximum gain mode.

Rejection events group failed attempts immediately preceding the same accepted update. Rejected attempts never enter products. Before windows exclude the event update; after windows start at that update. Require both complete windows. The force associations use previous windows only (exclude current update), stratified by accepted-step decile; force doubling means F_post > 2 F_pre. Dissipation ratio D=(E_previous-E_post)/(Q F_pre^2 dt_used). No interpolation. These are descriptive associations, not independent samples or causal inference. No comparison to an actually rerun perturbed trajectory is made.

## Files
- inputs/parent_v49_sendback.zip: entire verified parent with embedded v43a ledgers and prior genealogy.
- scripts/inspect_population_geometry_v50.py: generator, authentication, direct product self-test, spectral/window analysis, controls, rejection analysis, plots, reports.
- scripts/run_on_server.sh: verifies source manifest, launches only derived data analysis.
- requirements.txt: runtime dependencies; ENVIRONMENT.txt records preflight versions.
- csv_dictionary.json: explicit output column semantics, units and conventions.
- preflight/: actual reduced spectral-grid execution, using both entire ledgers (not shortened trajectories). See run_report.json, scientific_summary.json, SCIENTIFIC_REPORT.md; all data and plot are hashed in output_sha256.txt.
- spectral_summary.csv: global and maximum contiguous log gains by sampled eigenvalue and Q.
- horizon_windows.csv: fixed-length overlapping windows, fractions and maxima.
- order_controls.csv and control_windows.csv: same measures for reordered or constant dt schedules.
- rejection_events.csv: individual rejection-aligned window pairs; rejection_summary.csv aggregates medians and fractions.
- force_associations.csv: counts of low D, rejection events and force doubling by prior gain sign, step decile, horizon and mode.
- ledger_summary.csv: accepted/rejected counts and numerical clock.
- diffusion_eigenvalues.npz: radial and axial spectra (sorted). Use tensor sums for full spectrum.
- finite_horizon_geometry.png: generated visualization.

## Run
From the directory containing the extracted bundle:
```
B=population_geometry_finite_horizon_spectral_growth_adaptive_compensation_v50_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" --full --out-dir population_geometry_v50 2>&1 | tee population_geometry_v50.log
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v50 population_geometry_v50.log "$B"
```
Omit --full for preflight-sized analysis. Use a fresh output directory to avoid mixing runs.

## Interpretation limits
Frozen diffusion eigenmodes exclude potential, nonlinear coupling, constraint projection, floor, and adaptive feedback. The accepted historical scalar dt sequence is an externally imposed schedule in this audit. Gains are not field amplitudes; no physical time, metastability, bifurcation, or historical spatial mechanism is certified. W4 only. Overlapping windows are dependent. Maximum over sampled modes is not a continuous or exhaustive spectral certificate. Any claim of compensation is limited to this surrogate and the specified horizons. The original solver remains unchanged.
