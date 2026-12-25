# V51 scientific report

- Q216: positive debt at 920 rejection cycles; 918 close; median closure 33.0 accepted steps; median first-step share until closure 0.03685725016019678.
- Q1269: positive debt at 600 rejection cycles; 599 close; median closure 40.0 accepted steps; median first-step share until closure 0.03265504438064333.

## Payment attribution
- Q216, rejection_accept: share of total payment 0.03677956.
- Q216, hold: share of total payment 0.9540751.
- Q216, increase: share of total payment 0.00914534.
- Q216, decrease: share of total payment 0.
- Q1269, rejection_accept: share of total payment 0.033627574.
- Q1269, hold: share of total payment 0.95613697.
- Q1269, increase: share of total payment 0.010235454.
- Q1269, decrease: share of total payment 0.

## Cycle exceptions
- Q216: 1 complete positive-start cycles without closure; 918 closed and then had new debt before next rejection; terminal debt 10.714911.
- Q1269: 1 complete positive-start cycles without closure; 598 closed and then had new debt before next rejection; terminal debt 10.850079.

## Scope
- Frozen scalar pure-diffusion modes; no actual spatial amplitudes, physical time, or nonlinear feedback.
- Debt is reflected log gain since the running minimum, not conserved energy or memory. Closure refers to this diagnostic with tolerance 1e-9.
- Cycles are disjoint from first accepted step after a rejection through the step before the next rejection; final cycle right-censored if not closed. A new positive debt after closure is not inherited debt.
- Hypothetical first factor uses first rejected dt with all subsequent accepted dt held fixed; not an admissible solver trajectory.
- Events and modes are descriptive dependent observations, not independent trials. Finite spectral sample, no all-mode certificate.
