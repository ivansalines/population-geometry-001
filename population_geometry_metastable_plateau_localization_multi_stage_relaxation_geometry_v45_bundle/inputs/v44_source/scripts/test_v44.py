#!/usr/bin/env python3
"""Synthetic metrology tests; never import or call the soliton solver."""
import tempfile
from pathlib import Path
import numpy as np
from inspect_population_geometry_v44 import clock, parse, interval, infer_w, gaussian_fingerprint, agrees, first, last_entry

def sim(seed,period=50,growth=1.2,cap=.005,n=1203):
    rng=np.random.default_rng(seed); dt=.0001; vals=[0.]; rows=[dict(k=0,dt=f'{dt:.3e}')]
    for k in range(1,n+1):
        r=int(rng.choice([0,1,2],p=[.97,.025,.005])) if dt>1e-5 else 0
        dt/=2**r; vals.append(vals[-1]+dt)
        if k%period==0 and r==0:dt=min(cap,growth*dt)
        if k==1 or k%500==0 or k==n:rows.append(dict(k=k,dt=f'{dt:.3e}'))
    exact=np.diff(np.asarray(vals)[[x['k'] for x in rows]])
    for clamp in (None,cap):
        c=clock(rows,period,growth,clamp,None)
        assert np.all(exact>=c['block_lo']-1e-12) and np.all(exact<=c['block_hi']+1e-12)
for seed in range(100):sim(seed)
# No-growth span, rejects and rounded proposed-step endpoints.
assert interval('6.610e-04')==(.00066095,.00066105)
assert agrees(.000661020798,'6.610e-04')
try:clock([dict(k=0,dt='1.000e-04'),dict(k=1,dt='2.000e-04')]);raise AssertionError('impossible increase accepted')
except ValueError:pass
assert first(np.array([False,True,False,True]))==1 and last_entry(np.array([False,True,False,True]))==3
with tempfile.TemporaryDirectory() as td:
    p=Path(td)/'test.log';src='''=== Aggressive relaxation to Q = 216 ===
Initial: E=1.542170810809e+02, Q=2.160000000000e+02, dt=1.000e-04
 step=     1 E=1.542145499845e+02 Q=2.160000000000e+02 λ=1.331124e+00 dt=1.000e-04 relΔE=1.641e-05 ||F||=3.428e-01
 Converged (aggressive): step=1, E=1.542145499845e+02, Q=2.160000000000e+02, dt=1.000e-04, ||F||=3.428e-01
=== Stability test (damped inertial dynamics) ===
 step=   300 E=1.1 Q=216
''';p.write_text(src);q,rows,status,t=parse(p);assert q==216 and len(rows)==2 and status=='Converged';assert infer_w(q,rows[0]['E'],gaussian_fingerprint())==4
    p.write_text(src+src)
    try:parse(p);raise AssertionError('multi-run file accepted')
    except ValueError:pass
    p.write_text(src.split(' Converged')[0]+'  !! dt è sceso sotto dt_min, mi fermo (stiffness).\n');assert parse(p)[2]=='Stiffness'
print('V44 SELF TEST PASS: 100 synthetic adaptive schedules with and without cap, rounding, impossible growth, sparse persistence, W fingerprint, duplicate terminal sample, multi-run rejection and stiffness isolation')
