# Population Geometry v45 — Metastable Plateau Localization & Multi-Stage Relaxation Geometry Audit

## Purpose and provenance
The historical step pennants at W1 Q200 and W2 Q789 are dominated by different energy-progress stages in v44. This audit asks where the numerical trajectory spends its accepted updates, whether residence is localized in a narrow energy band, whether the location shifts along Q, and whether the exit is faster than the preceding residence. “Metastable” is a hypothesis, not a result or a physical certificate. No solver is imported or run. The complete v44 source tree and authenticated full v44 outputs are retained under `inputs/`. The parent output manifest is pinned to SHA256 `bab26791f74ee502ae1170d289ee1ef5e925f226d073c760ea14849e16b08230`. The two complete accepted-step ledgers and three original reference logs are embedded in that tree. External historical logs must match the v44 SHA256 and the initial Gaussian energy fingerprint, Q and status. Missing or changed logs fail full coverage instead of being imputed. The W2 Q216 embedded log is an original duplicate of the target key, not another trajectory. The external source logs remain on NFS; exact printed relaxation samples are exported with their hashes for reuse. The source manifest records all bundled files, excluding itself and Python caches.

## Run
Requires Python 3.10+ and NumPy, pandas, matplotlib (see requirements). The full command from the directory containing the extracted bundle:

```bash
B=population_geometry_metastable_plateau_localization_multi_stage_relaxation_geometry_v45_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
  bash "$B/scripts/run_on_server.sh" --nfs-root /nfs-mount \
  --out-dir population_geometry_v45 2>&1 | tee population_geometry_v45.log
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v45 population_geometry_v45.log "$B"
```

Full scope is the 861 parent targets and two W4 controls. The 861 cases lie below Q2000; NFS path `winding_<n>_bi/esecuzione_<Q>.log`. No scanning of `bi2` is needed. The three embedded logs are used where available. To run only the three embedded historical trajectories and two exact controls, add `--preflight` and use a separate output directory. The supplied preflight includes coarse stage bounds for all 719 v44 convergent cases, not fine measurements on all those cases. The full scope retains 144 stiffness histories but excludes them from equilibrium-normalized stages. Full results have not been generated here.

## Methods
Let p=(E_initial-E)/(E_initial-E_terminal), using the solver's printed diagnostic energy. E_terminal is the converged run's numerical endpoint; it is not an independently proven energy minimum. Under monotonic energy, crossing brackets use the previous possible crossing sample and the first certain crossing sample (rounded print intervals). If no certain crossing can be established earlier, termination supplies the endpoint bound because p=1 by definition. First crossing on the dense reference uses accepted-state nodes. Sparse crossing point estimates use linear interpolation between reported samples, not interpolation of the actual hidden states. p=1 is explicitly assigned to numerical termination, even when printed energy becomes constant earlier. Coarse stages use p=0, .5, .9, .99, .999, .9999, 1. Stage step bounds are nonnegative differences of endpoint brackets. Coarse time bounds conservatively subtract parent cumulative bounds; fine time bounds use full intervening block bounds without subtracting unrelated uncertainty. Duration estimates use v44's trapezoid clock with two-reference scaling, clipped to block bounds, and holdout scaling for W4. The parent clock growth rule assumes increases only every 50 accepted steps by at most 1.2; no cap or floor is asserted for historical runs. These are conditional deterministic bounds, not confidence intervals. Transfer of W4 scaling to W1/W2 remains unvalidated. Step counts do not measure physical time.

Fine windows have fixed widths .01, .02, .05 in p, stride .005, with the final window ending at .999 included. The p>.999 tail is analyzed separately in stages, preventing it from automatically dominating the access-window scan. Each width yields two winners: highest estimated accepted-update residence and highest estimated numerical-time residence. The earliest listed window is selected for exact ties; near ties are counted. The candidate center range contains all windows whose upper bound reaches the chosen window's lower bound; a resolved disjoint dominance flag is true only if all nonoverlapping alternatives have smaller upper bounds. Overlapping windows are not independent. Peak location can shift simply with window width, and boundary maxima are possible. Scale persistence reports the range of centers and common intersection, not a certification of a plateau. Neighbor speed ratios are winner duration divided by duration of a neighboring equal-width window, so values >1 mean a faster neighbor; only available inside [0,.999]. Ratio bounds use conservative duration bounds, and zero/undefined denominators produce missing values. Median/min/max force and lambda use samples whose energy progress lies inside the winning window; historical force/lambda are pre-update quantities paired with post-update energy, unlike dense post-state force. They are observational, not causal. Lambda is not emitted for dense controls. Adjacent profiles compare only Q and Q+1 among matched convergent trajectories; never connect across stiffness gaps. No physical time, continuous passage across Q, gate action, barrier or metastability is established. To establish a physical slow mode would require separate perturbation/spectral and solver-step sensitivity tests.

## Files and interpretation
- `scripts/inspect_population_geometry_v45.py`: parent authentication, source-log parsing using the v44 parser, sample export, windows/stages and local geometry.
- `scripts/test_v45.py`: artificial localized residence, stage partition, rounding and sparse crossing coverage, terminal plateau convention, invalid energy rejection.
- `scripts/finalize_v45.py`: plots, scientific summary/report, column dictionary, output SHA256 manifest.
- `parent_stage_bounds.csv`: 6 coarse stage rows per v44 converged key; step-share bounds independent of calibrated time; coarse T bounds may be broad.
- `window_residence.csv.gz`: every candidate window, not only maxima; historical and exact modes separate.
- `dominant_windows.csv`: winners per mode, width, criterion, conditional dominance, speed ratios, force/lambda sample statistics.
- `stage_residence.csv`: fine replay of coarse stage durations, both modes.
- `reference_localization.csv`: sparse vs exact winner center and share comparison for each width and criterion; 12 comparisons, two cases only.
- `adjacent_localization.csv`: signed shifts along Q without bridging gaps.
- `scale_persistence.csv`: center span/intersection across the three widths.
- `log_inventory.csv`, `missing_logs.csv`: original source hashes, coverage and status. Stiffness source rows are kept in `historical_samples.csv.gz`; no equilibrium normalization for them.
- `historical_samples.csv.gz`: printed tokens, including initial and final rows, preserving their precision. Does not include inertial stability test or original full text.
- `parent_stage_geometry.png`, `fine_localization.png`: population views, respectively coarse and fine; absence of fine preflight points is expected except the embedded W2 log.
- `run_report.json`, `scientific_summary.json`, `SCIENTIFIC_REPORT.md`, `csv_dictionary.json`, `output_sha256.txt`: scope, findings, limitations, field definitions and integrity. Source scripts and parent outputs are retained for independent reproduction.

## Preflight result
Parent coarse bounds: W1 Q200 spends 94.60722–94.63354% of accepted updates in 90–99% energy progress; W2 Q789 spends 98.04445–98.06537% in 50–90%. Across the two W4 controls, 11/12 fine-window winner centers agree exactly and the remaining difference is .005 in p. All 12 exact centers are within the sparse conditional candidate ranges. This tests localization at the chosen resolution, not a universal calibration. Full fine localization of the two pennants is pending the server run.
