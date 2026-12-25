# Population Geometry v38 — Residual Aperture, Yield-Zone Susceptibility & Geometric Scar Discrimination Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Motivation
The v37 zero-locus audit revealed locally vacated cells with small positive bracket clearance that increases with distance from a sampled loss. The question is whether a recently traversed region is preferentially susceptible to a subsequent challenge, and whether such susceptibility survives after apparent closure. Original observation (Ivan Salines): «Zona di cedimento e cicatrice nel calibro. Attraversamento, apertura residua e zona di cedimento. Quando attraversi, il varco non si chiude di colpo ma resta aperto per un tratto tendendo a richiudersi, creando una zona di cedimento privilegiata. Anche quando arriva a chiudersi resta una cicatrice, e se viene spinta bene successivamente tende a farsi attraversare. Da cercare e misurare dentro un calibro.» A subsequent hypothesis is that decreasing the temporal separation of opening and relaxation decreases their distinguishability. Neither is assumed true for the population.

## A. Static geometric challenge
Authenticate v28–v37 and reconstruct the v1 eligible energy graph. Use the same covariant finite-difference extractor and compare counts at the v37 sampled weights. Replay sampled transitions up to each test weight. Recently vacated means last loss within 0.05 in t, currently status 6 (no crossing); never-observed controls have not been a ridge at any sampled weight up to the test and are also status 6. Greedy one-to-one pairing within W, Q distance <=150, clearance within a factor two; cost = abs(log clearance ratio)+abs(delta Q)/150. Unmatched targets retained. The labels describe a static parameter sweep, not material histories. No statistical independence or causal inference is implied. Local perturbation support, spectral margins and other variables can differ in pairs.

At fixed alpha and t challenge the energy graph by both signs of exact v33 witness directions, strong/weak and left/right when present. Amplitudes 1e-8, 3e-8, 1e-7, 3e-7, 1e-6. Smoke: strong only and endpoints. The graph metric changes with energy; the elevation scale alpha is fixed. Exact rational constraints and nine roots per replay, beta, h1 boundary normals checked. h2 normals reported but not constrained. For each cell report signed challenge direction, all sampled extraction statuses, bracket existence independent of spectral gates, first sampled amplitude with a ridge or bracket, and nonmonotone ridge response. A blank first hit means no detected hit on sampled support; invalid support is separately flagged. Do not equate absence of hit to absence of susceptibility; do not infer a continuous threshold or assume monotonicity. Check return to exactly the original graph after the probes: state-free evaluation must be identical. Aggregate paired recent/control hit rates only over pairs with valid support at every sampled amplitude.

Full scope: alpha=1,1.375,2; h,r independently 1,2; t=.6,.625,.65,.675,.7,.725,.75,.875,1. Smoke: alpha=1,h=r=1,t=.65,.675,.7. No physical clock is present.

## B. Independent synthetic relaxation calibration
Let A(s)=0.8 exp(-s/tau_A), M(s)=M0 exp(-s/tau_M) after release. These are imposed, not fitted. A is normalized residual aperture; M is a hidden susceptibility variable. The instantaneous probe law A+(1+M)P >=1 gives Pcrit=(1-A)/(1+M). Compare with virgin threshold 1 AND aperture-matched threshold 1-A to separate opening from memory. Closure is operationally A<=0.01. Negative control M0=0; positive controls M0=.6 with tau_M/tau_A=4,1,.25. All times are synthetic units. The L2 cosine between two causal exponential kernels (opening tau_A=1 at s=0; second tau_M at s=delay>=0) is 2 sqrt(tau_M)/(1+tau_M) exp(-delay), and distinction is sqrt(1-cosine^2). This distinguishes observational overlap from actual changes in a dynamical law. No fitted relaxation time, memory, or scar is asserted for the population. A future real-time protocol needs authenticated stateful dynamics (e.g. Q550), first crossing, release, delay sweep, aperture-matched and virgin controls, identical rechallenge, threshold bracketing and integration convergence. Do not transplant synthetic parameters to that model.

## Outputs
- `matched_cells.csv`: static target/control selection and age since sampled loss; unmatched rows are retained.
- `challenge_thresholds.csv`: all sampled statuses compressed as semicolon-separated codes, bracket sequence, first-hit amplitudes, validity and nonmonotonicity, baseline geometry.
- `challenge_summary.csv`: paired detection counts; denominator is matched pairs with all samples valid. Counts may repeat cells across settings.
- `static_return_controls.csv`: deterministic re-evaluation after challenge; zero is required, not evidence of physical recovery.
- `parent_count_checks.csv`: v37 extraction counts reproduced at challenge weights.
- `root_replay.csv`: exact root and beta preservation for each witness amplitude sign and root case.
- `boundary_replay.csv`: maximum absolute boundary normal component difference.
- `synthetic_relaxation.csv`: imposed opening and memory times and matched thresholds.
- `synthetic_kernel_overlap.csv`: analytic overlap and distinction for different synthetic delays and time ratios.
- `scientific_summary.json`, `SCIENTIFIC_REPORT.md`, `run_report.json`, `csv_dictionary.json`, `output_sha256.txt`: scope, provenance, interpretation and hashes. Files are omitted only if no rows were generated.

## Running
Use Python 3 with numpy, pandas and scipy (requirements retained), one BLAS thread recommended. Run `bash scripts/run_on_server.sh --self-test` for synthetic checks, or pass `--parent-v1`, `--parent-v28` through `--parent-v37` as directories or authenticated sendback ZIPs, and an empty `--out-dir`. `--smoke` is a reduced replay. No solver-admissibility or continuous topology certificate. W is discrete; neither Q nor t is physical time.

## Local smoke outcome
The full v37 sendback (33 source and 14 output hashes) was verified. The v38 smoke authenticated 138 parent output files and tested 333 recent target records (not unique physical cells) across three weights, with both signs of the strong witness: 666 challenge rows, 49 ridge detections and 132 strict bracket detections. No recent target met the strict never-observed matching gate, so no preferential susceptibility comparison is available in this smoke. The full scan may also have empty comparison strata; do not treat these as negative evidence. All 64 root replays and three static return checks passed. The script `scripts/summarize_v37_sendback.py` reproduces the supplemental v37 terminal summaries from the original sendback ZIP.
