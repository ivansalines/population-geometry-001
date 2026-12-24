# Population Geometry v11 — Elementary Exchange Geometry & Pairing Order Transition Audit

Classification: NUMERICAL_DIAGNOSTIC_ONLY.

## Purpose and genealogy

Authenticate every output entry of the complete v8 and v10 parents, check their manifest linkage, then reconstruct the original cost and exhaustive permutation extrema from v8 pair primitives on exactly the inherited support. Accept either an output directory or a complete sendback ZIP for each parent. A preflight copy inside a sendback is not a parent. The two fixed halves and the odd-width singleton are unchanged; permutations describe alternative perturbation groupings, not physical transitions.

## Mathematical construction

For g(l,r)=|r-l|-|r+l|, let X_ij=g(L_i,R_j)+g(L_j,R_i)-g(L_i,R_i)-g(L_j,R_j). The pair indices run from 1, in ascending radius order. The singleton cancels in every exchange. The signed threshold function f_x(t)=sign(x) 1_{0<t<|x|} gives g=-2 integral f_l f_r dt. Therefore X_ij=2 integral (f_Li-f_Lj)(f_Ri-f_Rj) dt. The two threshold differences each have a fixed sign, so X has the sign of (Li-Lj)(Ri-Rj) whenever nonzero. Its magnitude is twice the nonnegative overlap integral. The script evaluates this independently by summing four interval intersections (positive and negative parts on each side). Zero overlap is a statement about the nominal data; it is not a certified physical zero.

Use the conservative 2*G_screen for differences of margins, and sums of the individual primitive screens for signed order differences. Record all three resolved/unresolved states. Distinguish zero nominal overlap from nonzero overlap below the screen. Compare the existence of an improving or worsening elementary swap with the existence of an improving or worsening arbitrary permutation, pointwise and at roots. No implication of local optimality is assumed in advance. Recompute all root permutations; at each root construct deterministic insertion-sort paths to both extrema, allowing flat steps. Signed L ordering is fixed and R assignments are sorted in ascending (minimum) or descending (maximum) order. Adjacent steps in signed-order space need not be adjacent in winding space. Check endpoints, telescoping and monotonicity within the arithmetic screen.

Every contiguous Q segment is kept separate. Opposite resolved signs can be separated by a long unresolved run, so `Q_event` is only a descriptive chord interpolation between bracket endpoints, not a localized zero or a physical event time. The bracket endpoints and unresolved gap length, and the full state runs, are the primary observations. Q is a parameter, not time. Root fields interpolate primitives before applying the absolute-value map. The odd singleton magnitude at lattice samples is reconstructed from common activity minus the paired contribution; at roots it is inherited from authenticated v10 permutations. Neither enters X. All kappa references are inherited unchanged from v10 and not used for selection.

## Run

```bash
cd /nfs-mount
B=population_geometry_elementary_exchange_geometry_pairing_order_transition_v11_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
  bash "$B/scripts/run_on_server.sh" \
  --parent-v8 population_geometry_v8 --parent-v10 population_geometry_v10 \
  --out-dir population_geometry_v11 2>&1 | tee population_geometry_v11.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v11 population_geometry_v11.log "$B"
```

Output directory must be empty. Optional `--self-test` runs synthetic checks without parents; `--summary-only` omits pointwise export and HTML; `--no-plots` skips HTML. Run the default mode for the sendback. Python 3.6 is not supported/tested.

## Outputs

- `root_exchange_summary.csv`, `root_exchanges.csv`: root positions, signs, elementary changes and parent extrema.
- `exchange_fields.csv.gz`: pointwise exchanges, order differences, arithmetic screen, threshold overlap, radius indices.
- `exchange_events.csv`, `exchange_state_runs.csv`: resolved opposite-sign brackets and contiguous sign-state runs of the exchange and the two signed order differences.
- `root_sort_paths.csv`, `root_path_summary.csv`: deterministic paths to both permutation extrema at the collective roots, including flat steps.
- `segment_summary.csv`, `kappa_postselection.csv`: segment counts and unchanged kappa references.
- `exchange_geometry.html`: interactive root map.
- `run_report.json`, `output_sha256.txt`: diagnostic summary and output hashes.

## Preflight

Full local numerical replay and export completed with Python 3.13.5, NumPy 2.3.5, pandas 2.2.3. The included preflight directory retains the full report, all small CSVs, HTML, and log. `full_output_sha256.txt` preserves the full output manifest, including the large compressed exchange field not duplicated in this archive. `SOURCE_SHA256.txt` authenticates the bundle's actual contents. Server versions may differ; compare numerical fields and tolerance-aware errors rather than requiring byte-identical hashes across environments. No new solver run or physical stability certificate, no independent solver error bound, no continuum sign certification. All observations are from correlated selected windows.
