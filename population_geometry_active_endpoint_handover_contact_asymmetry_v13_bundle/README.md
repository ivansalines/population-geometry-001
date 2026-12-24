# Population Geometry v13 — Active Endpoint Handover & Contact Asymmetry Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Aim and ancestry

Authenticate every output in v8 and v12 manifests and verify v12's v8 manifest link. Read v8 primitive paired fields and v12 contact fields/events. Keep the same windows, halves, exchanges and contiguous Q support. Reconstruct the four folded threshold intersections (pp, pn, np, nn); compare each sampled overlap with v12. No solver run, physical perturbation, fitted kappa or extrapolation. Kappa postselection is copied unchanged. Parent paths may be output directories or complete sendback ZIPs.

## Geometry and slope budget

Use primitive order (Li,Lj,Ri,Rj), with endpoint labels 0 (structural zero), +/-1 (Li), +/-2 (Lj), +/-3 (Ri), +/-4 (Rj). Each sign selects a primitive or its negative. For each channel, the lower active endpoint is the maximum of the folded lower bounds, and the upper active endpoint is the minimum of the folded upper bounds. The overlap is their positive difference. Ties use a deterministic choice; do not infer a physically unique owner. Nonpositive channels contribute zero.

On adjacent Q samples linearly interpolate each primitive. Split cells at every interior root of x_i=0 or x_i +/- x_j=0. Subcell fractional lengths <=1e-13 are discarded and counted. On each open subcell, midpoint selectors determine the affine overlap and slope exactly for the nominal interpolant, up to float arithmetic. Record label changes on channels positive on both sides; a contact-only degeneration can still sit between two active subcells. The eight isolated-touch candidates inherited from v12 are recorded and excluded from the closed-lobe moment budget. No uncertainty-aware certification of endpoint ownership is attempted.

Let c be the signed endpoint coefficient vector of a channel (zero when inactive) and r the primitive slope vector. Its overlap slope is s=c dot r. Between two subcells use the symmetric exact product split

    delta s = delta c dot mean(r) + mean(c) dot delta r.

Assign the first term to endpoint handover when the channel is positive on both sides, otherwise to channel activation/deactivation. The second term is primitive rate change. At interior cell breakpoints the primitive rates are constant; at sample knots they can change. This split is a specified algebraic convention, not a causal counterfactual. Contributions are signed and can cancel.

For a complete positive lobe with zero endpoints A,B, width W=B-A, midpoint M=(A+B)/2, opening slope a>0 and closing slope -b<0, continuity and integral of the slope equal to zero imply

    b-a = -(2/W) sum_k (Q_k-M) delta s_k.

Indeed sum delta s=-b-a and a W + sum (B-Q_k) delta s_k=0. Apply the same moment weights to the handover, channel and primitive terms. This reconstructs the asymmetry difference, not just the sum of changes in slope. Censored lobes, isolated-touch candidates and nonpositive edge slopes are excluded from valid moment statistics. The result is a descriptive identity of the interpolant, not a certified physical law.

## Usage

From the parent workspace:

```bash
B=population_geometry_active_endpoint_handover_contact_asymmetry_v13_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
  bash "$B/scripts/run_on_server.sh" --parent-v8 population_geometry_v8 \
  --parent-v12 population_geometry_v12 --out-dir population_geometry_v13 \
  2>&1 | tee population_geometry_v13.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v13 population_geometry_v13.log "$B"
```

Use a new/empty output directory. `--self-test` runs synthetic tests only. `--summary-only` skips the active-subcell export and HTML. The launcher checks source and preflight hashes before execution. The parent v12 reference module is the actual archived source used for geometry and key definitions; parent_reference provides authentication and CSV parsing. Full local execution against authenticated sendbacks is preserved in preflight (including output manifest and smoke.log). Different library versions can change HTML or last-digit serialization; compare numerical replay and record environment.

## Outputs

- `contact_endpoint_replay.csv`: reconstructed directed contacts, active labels and slopes, v12 matching flag.
- `endpoint_handovers.csv`: all internal active-region events with label changes, channel changes or primitive slope updates, before/after labels and signed slope jump components.
- `lobe_asymmetry.csv`: paired boundary labels, opening/closing slopes, signed moment budget, residual, validity/censoring flags and counts. Continuous nominal lobes can differ from sampled overlap runs.
- `segment_summary.csv`: per-exchange coverage and handover counts.
- `w3_w7_active_subcells.csv`: example nominal subcell profiles.
- `active_subcells.csv.gz`: active-channel labels, overlap at midpoint and slope for all active affine subcells.
- `endpoint_handover_geometry.html`: scatter of complete lobe edge ratios and handover counts.
- `kappa_postselection.csv`: unchanged inherited references.
- `run_report.json`, `output_sha256.txt`: genealogy, counts, errors and output authentication.

## Limits

The same correlated solver population is reused; screens inherited from previous audits do not bound solver uncertainty. All interior endpoint switches and slopes are nominal piecewise-linear parameter-space observations, not time events, physical activation, or certified subunit geometry. Even a small nominal replay error establishes only computational consistency. No continuous solver interpolation is independently verified. Python 3.6 compatibility has not been tested.
