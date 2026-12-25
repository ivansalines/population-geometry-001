# v46 — Bottleneck scaling audit

Parent authenticated: 159 source and 16 output entries. No solver used.

- W1: fixed-window steps grow 12.395x; sampled minimum force falls 60.337x; reconstructed effective step span ratio 1.0206. Conditional time-growth lower bound 1.9585.
- W2: fixed-window steps grow 4.506x; sampled minimum force falls 15.963x; reconstructed effective step span ratio 1.0162. Conditional time-growth lower bound 0.71509.

## Force-zero holdout (sampled minimum, half-power)
- W1, held out 1: training-only force zero Q=200.143232; endpoint prediction/observed=0.962487; heldout log RMSE=0.038235.
- W1, held out 3: training-only force zero Q=200.095939; endpoint prediction/observed=1.138011; heldout log RMSE=0.174967.
- W2, held out 1: training-only force zero Q=789.882060; endpoint prediction/observed=0.953163; heldout log RMSE=0.047970.
- W2, held out 3: training-only force zero Q=789.852956; endpoint prediction/observed=0.960194; heldout log RMSE=0.046090.

## Limits
- Critical Q values are hypothetical, not observed; next stiffness status does not establish a bifurcation.
- Final 15 points and energy anchors selected retrospectively from v45; holdouts test regression, not independent discovery.
- Time reconstruction calibrated only on W4; conditional bounds and point estimates are distinct.
- Sampled pre-update F is paired with post-update E; its minimum is not a continuous minimum or spectral eigenvalue.
- No physical time, metastability, bifurcation or gate causality established.
