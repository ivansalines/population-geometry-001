# Population Geometry v10 — Pairing Geometry & Dominance Suppression Audit

## Scope and invariants

Counterfactual reassignment of the right-hand members of the v8 reflection pairs. The two halves, all signed primitive values, their sums, the odd singleton and the collective equilibrium are kept fixed. No physical perturbation, new solver execution or dynamical stability claim is made. Only the windows selected in v7/v8 are examined. Each segment is contiguous in the integer Q lattice; no interpolation crosses support gaps.

For each sample and primitive-interpolated collective root, enumerate all n! bijections between the two halves (n=2,3,4). The identity permutation is the original radial pairing. Pair indices are one-based, ordered from innermost to outermost. An alternative permutation assigns right index p[i] to left index i; displacement is the sum of absolute index changes (a descriptive index cost, not a physical metric).

G_pi = sum(|R_pi-L|-|R_pi+L|) - |Z|. Each term equals -2 sign(L R_pi) min(|L|,|R_pi|). The singleton Z is unchanged. For odd widths it contributes only to the common channel. The sorted same-order and reverse-order assignments yield the nominal minimum and maximum, respectively. Their extrema are independently checked against exhaustive enumeration on sampled fields. This follows from representing the pair cost as -2 times the integral of the product of signed threshold indicators: the indicators are monotone in their signed argument at every threshold, so rearrangement applies. No optimization or fitting of the original pairing is performed.

The inherited G screen is 2 times the sum of primitive arithmetic screens. A resolved sign requires a strict inequality against this screen; comparisons against the original use twice the G screen. These screens are not solver error bounds. A normalized position is emitted only when the nominal permutation span exceeds twice the screen. Extrema and argmin/argmax are nominal; a tie is represented by the first lexicographic permutation. Index fields max_index/min_index are zero-based lexicographic indices. Counts n_better/n_worse compare margins using the doubled screen. All-positive/all-negative flags require every allowed permutation to have the specified resolved sign. The both_signs flag requires at least one resolved positive and one resolved negative. No probability is inferred from permutation counts.

At roots, interpolate individual primitive terms first, then calculate absolute values. Fixed-permutation event profiles use sampled G_pi and the inherited crossing algorithm (interpolation between resolved opposite signs). Each fixed permutation is held throughout a contiguous segment. Pointwise extrema can switch permutations and are not the profile of a single pairing. Crossings are descriptive, not proofs of continuous or unique zeros. Original event topology, sample brackets and interpolated positions are replayed from v8. The input field and primitive-root G are checked against both parents, and the two half sums and collective sum are checked against v8/v9. v9's link to the exact v8 manifest and the common v3 ancestor are verified. All listed output hashes in both parents are authenticated before use.

Kappa references (1/6 and the two autonomous formulas) are evaluated only after selection, at lower, center and upper winding anchors. The implied anchor is a coordinate, not a fitted physical winding.

## Run

Python 3.13 recommended; NumPy, pandas, Plotly. Run from the directory containing the parent output directories (or pass complete sendback ZIP paths). Output directory must be new or empty.

```bash
B=population_geometry_pairing_geometry_dominance_suppression_v10_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
  bash "$B/scripts/run_on_server.sh" --parent-v8 population_geometry_v8 \
  --parent-v9 population_geometry_v9 --out-dir population_geometry_v10 \
  2>&1 | tee population_geometry_v10.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v10 population_geometry_v10.log "$B"
```

`--self-test` runs a synthetic check. `--summary-only` omits the large sampled-field CSV and HTML; `--no-plots` skips only HTML. Parent files must include the complete v8 and v9 exports (not summary-only output). The preflight was run on the authenticated server sendbacks in summary-only mode; full export and Plotly rendering are not part of that preflight. The exact numerical output, code, requirements, log and hashes are retained. Python 3.6 compatibility is not tested.

## Outputs

- `root_pairing_extrema.csv`: one row per collective equilibrium, exact permutation range, sign counts and original position.
- `root_permutations.csv`: all root permutations, weighted concordant/discordant contributions and singleton penalty. Pair sign counts are nominal; margin sign uses the arithmetic screen.
- `fixed_permutation_summary.csv`, `fixed_permutation_events.csv`: fixed permutations on each segment and all resolved sign crossing brackets; these are not moving optimal assignments.
- `segment_summary.csv`: pointwise sign robustness and counterfactual sign changes by segment.
- `pairing_fields.csv.gz`: sampled extrema, original position, flags and counts (full mode).
- `pairing_geometry.html`: root-range scatter plot for the unit stride, three-point method (full mode).
- `kappa_postselection.csv`, `run_report.json`, `output_sha256.txt`: references, audit totals, replay errors, assumptions and file hashes.

Classification: NUMERICAL_DIAGNOSTIC_ONLY.
