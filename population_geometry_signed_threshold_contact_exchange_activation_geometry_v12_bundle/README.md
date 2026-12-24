# Population Geometry v12 — Signed Threshold Contact & Exchange Activation Geometry Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Purpose and genealogy

Authenticate every output entry of the complete v8 and v11 parents, check their manifest linkage, then reconstruct all v11 exchanges from the v8 primitive pair fields, at the Q lattice and at the collective roots. Accept output directories or complete sendback ZIPs; preflight copies inside sendbacks are excluded. The fixed halves and odd singleton remain unchanged. No new solver calculation is performed.

## Geometry and resolution

For each exchange use the sorted signed ranges between Li,Lj and Ri,Rj. Split each range into its positive part and the reflection of its negative part onto the nonnegative threshold coordinate t. The overlap integral is the sum of all four intersections (pp,pn,np,nn), not just the same-side intersections. For two nondegenerate intervals [a,b],[c,d], the signed clearance chi=min(b,d)-max(a,c). Positive chi gives overlap; negative chi gives separation. The reported aggregate chi is the maximum over eligible nondegenerate pairs; it is NaN if none exist. The nominal state codes are 0 absent eligible intervals, 1 separated, 2 exact nominal contact, 3 overlapping. Zero-length interval collapse is not classified as contact. No floating-point exact equality is treated as a physical zero.

For each primitive use its inherited arithmetic screen to construct conditional endpoint intervals. Monotonicity of min/max and clipping gives conservative lower and upper overlap bounds, summed over all four intersections. These may overestimate uncertainty because shared endpoint dependencies are ignored. Robust state codes: 0 no possibly nondegenerate interval pairs, 1 all possible pairs strictly separated, 2 ambiguous (including possible contact), 3 positive lower bound on total overlap. These are conditional statements on the stipulated primitive intervals, NOT solver error estimates or rigorous interval-arithmetic certificates. The v11 exchange sign still uses its own conservative 2*G_screen, and is replayed unchanged. The overlap bounds distinguish geometric overlap from the more conservative exchange resolution test.

Within each adjacent unit Q cell of contiguous support, interpolate the four primitives linearly. All possible changes of the folded interval endpoint order occur at primitive zeros or pairwise equalities x_i=+/-x_j. Examine every cell containing such a candidate (or an observed overlap state change); partition at all interior breakpoints and classify the subcells by their midpoints. In cells without ordering changes the overlap is affine and no interior activation/deactivation can be missed in the nominal interpolant. Record activation/deactivation contacts, plus isolated zero-touch candidates between positive subcells (floating point tolerance 32 eps times the maximum primitive magnitude). Isolated candidates and interpolated positions are descriptive, not physical roots. A contact classification uses nondegenerate intervals at the computed contact; DEGENERATE_OR_MIXED marks absent eligible intervals. Left and right slopes are one-sided derivatives within the neighboring affine subcells (per Q, not per time). Keep the adjacent sample bracket; no bridging support gaps. Compare each contact with interpolated v8 aggregate G and nearest inherited G boundary in the same segment, not a reconstruction of G from all primitives at the contact. No causal or temporal inference. Different windows and stencils are correlated; nearby cell events can share an endpoint. Q is a parameter.

Sampled overlap runs are retained with left/right censoring, first/last resolved exchange samples and unresolved leading/trailing sample counts. The separate table of resolved exchange transitions preserves all changes in the v11 sign state between adjacent samples, including direct sign reversals. Kappa references are inherited unchanged and never used for selection.

## Run

```bash
cd /nfs-mount
B=population_geometry_signed_threshold_contact_exchange_activation_geometry_v12_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
  bash "$B/scripts/run_on_server.sh" \
  --parent-v8 population_geometry_v8 --parent-v11 population_geometry_v11 \
  --out-dir population_geometry_v12 2>&1 | tee population_geometry_v12.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v12 population_geometry_v12.log "$B"
```

Output directory must be empty. `--self-test` runs synthetic checks (including randomized conditional overlap enclosure checks), `--summary-only` skips the large pointwise export and HTML, `--no-plots` skips HTML. Run the default mode for the sendback. Python 3.6 compatibility has not been tested.

## Outputs

- `contact_fields.csv.gz`: nominal/conditional states, signed clearance, four channel gaps/overlaps, overlap bounds, X and G on the inherited lattice. Channel labels p/n denote original signed half axes before folding.
- `contact_events.csv`: adjacent-cell contact brackets, nominal piecewise-linear contact positions, contact type, local overlap slopes, aggregate G and nearest inherited G event.
- `overlap_runs.csv`: sampled active runs, censoring, peak overlap and exchange resolution.
- `resolved_exchange_transitions.csv`: adjacent sample changes in the inherited resolved exchange sign.
- `root_contact_geometry.csv`: all root exchanges with contact geometry evaluated after primitive interpolation.
- `segment_summary.csv`, `w3_w7_contact_profile.csv`: coverage counts and detailed example profile.
- `kappa_postselection.csv`: unchanged parent references.
- `threshold_contact_geometry.html`: interactive contact map.
- `run_report.json`, `output_sha256.txt`: diagnostic summary and output hashes.

## Preflight

Full numerical replay, export and HTML generation succeeded locally on the actual authenticated sendbacks (Python 3.13.5, NumPy 2.3.5, pandas 2.2.3). A scalar NumPy serialization problem in the first report was fixed before the successful full run. Included preflight files are the actual small outputs and full HTML, log and output manifest; the 35 MB compressed contact field is not duplicated here and is reproducible with the default command. The source manifest authenticates actual bundled files; server versions may differ, so use tolerance-aware comparisons rather than assuming byte identity. No physical stability certificate, no independent solver uncertainty estimate, no continuum certification.
