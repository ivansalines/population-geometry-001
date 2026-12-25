# Population Geometry V52 — Scientific Report

Classification: LINEAR_DIFFUSION_SURROGATE_ONLY. No solver integration.

## Terminal states
- Q216: 10 accepted steps since rejection, hold age 10, dt 0.0006610207981, cycle dt ratio 1, 31 positive modes, joint debt 10.7149108.
- Q1269: 211 accepted steps since rejection, hold age 10, dt 0.001267541773, cycle dt ratio 2.0736, 114 positive modes, joint debt 10.8500788.

## Matched historical sections

Exact phase means equal age, hold age, and dt ratio; dt within factor 1.05. Force bands use pre-update force. Completed cycles only.
- Target Q216, source Q216, phase_dt5pct: n=403, median positive modes=41.0, median joint debt=14.8116889505.
- Target Q216, source Q216, phase_dt5pct_F2x: n=24, median positive modes=33.0, median joint debt=11.2558418496.
- Target Q216, source Q216, phase_dt5pct_F10x: n=78, median positive modes=33.0, median joint debt=11.404134025.
- Target Q216, source Q216, F2x_only: n=7320, median positive modes=0.0, median joint debt=0.0.
- Target Q216, source Q1269, phase_dt5pct: n=244, median positive modes=44.0, median joint debt=17.0708114454.
- Target Q216, source Q1269, phase_dt5pct_F2x: n=9, median positive modes=32.0, median joint debt=11.287397389.
- Target Q216, source Q1269, phase_dt5pct_F10x: n=30, median positive modes=33.5, median joint debt=11.6013009954.
- Target Q216, source Q1269, F2x_only: n=2545, median positive modes=0.0, median joint debt=0.0.
- Target Q1269, source Q216, phase_dt5pct: n=12, median positive modes=124.0, median joint debt=13.6717032881.
- Target Q1269, source Q216, phase_dt5pct_F2x: n=0, median positive modes=None, median joint debt=None.
- Target Q1269, source Q216, phase_dt5pct_F10x: n=2, median positive modes=116.0, median joint debt=11.3773472867.
- Target Q1269, source Q216, F2x_only: n=7334, median positive modes=0.0, median joint debt=0.0.
- Target Q1269, source Q1269, phase_dt5pct: n=8, median positive modes=131.0, median joint debt=15.5831515712.
- Target Q1269, source Q1269, phase_dt5pct_F2x: n=1, median positive modes=115.0, median joint debt=11.0295104155.
- Target Q1269, source Q1269, phase_dt5pct_F10x: n=1, median positive modes=115.0, median joint debt=11.0295104155.
- Target Q1269, source Q1269, F2x_only: n=2551, median positive modes=0.0, median joint debt=0.0.

## Frozen suffix controls

Transplant terminal debt onto the recorded subsequent accepted dt of up to 32 phase/dt matches per target/source. Selected by dt proximity then force proximity, not by debt outcomes. No feedback or state replay.
- Target Q216, source Q216: 32/32 simultaneous closures within observed horizon; median=11.0, range=10–22 steps.
- Target Q216, source Q1269: 32/32 simultaneous closures within observed horizon; median=14.5, range=10–22 steps.
- Target Q1269, source Q216: 12/12 simultaneous closures within observed horizon; median=54.0, range=46–86 steps.
- Target Q1269, source Q1269: 8/8 simultaneous closures within observed horizon; median=76.5, range=46–88 steps.

## Stop criterion controls

The nominal threshold admits exactly the actual terminal state in each ledger. Relaxed thresholds are descriptive sets of observed states, not alternate trajectories.
- Q216, force multiplier 1: eligible 1, internal 0, positive debt 1.
- Q216, force multiplier 2: eligible 7340, internal 7339, positive debt 3637.
- Q216, force multiplier 5: eligible 17329, internal 17328, positive debt 8619.
- Q216, force multiplier 10: eligible 25077, internal 25076, positive debt 12646.
- Q216, force multiplier 100: eligible 51542, internal 51541, positive debt 27430.
- Q1269, force multiplier 1: eligible 1, internal 0, positive debt 1.
- Q1269, force multiplier 2: eligible 2758, internal 2757, positive debt 1208.
- Q1269, force multiplier 5: eligible 6432, internal 6431, positive debt 3131.
- Q1269, force multiplier 10: eligible 9268, internal 9267, positive debt 4721.
- Q1269, force multiplier 100: eligible 19021, internal 19020, positive debt 10136.

## Limitations

- Frozen diffusion eigenmodes; no spatial fields, nonlinear tangent or physical memory.
- Exact age/hold age/relative dt matched within completed cycles; dt within factor 1.05; force within stated multiplicative bands. Cohorts descriptive, not independent samples.
- Matching may be sparse near convergence; no extrapolation to missing support.
- Suffix transplant freezes observed subsequent dt and does not replay feedback or solver state; simultaneous zero distinct from each initial mode closing at least once.
- 515 sampled positions, not all eigenmodes. Pre-update force is used for stopping criterion; energy and debt are post-update.

The two Q values do not identify a causal configuration effect independently of adaptive phase. Q1269 has very sparse exact-phase near-force matches. Suffix controls cannot establish what continuation of the actual solver would do.
