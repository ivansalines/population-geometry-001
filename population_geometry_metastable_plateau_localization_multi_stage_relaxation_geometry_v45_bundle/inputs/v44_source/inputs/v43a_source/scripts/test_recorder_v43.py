#!/usr/bin/env python3
import tempfile,json
from pathlib import Path
import pandas as pd
from accepted_step_recorder import AcceptedStepRecorder,digest
from inspect_population_geometry_v43 import inspect_ledger
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp); f=p/'fixture.txt';f.write_text('synthetic only')
 r=AcceptedStepRecorder(p,4,216,solver_source=f,protocol_file=f,initial_state_file=f,force_initial=1,energy_initial=2,force_gate=.4)
 r.record(accepted=True,dt_used=.1,force_norm=.5,energy=1.5)
 r.record(accepted=False,dt_used=9,force_norm=99,energy=99)
 r.record(accepted=True,dt_used=.2,force_norm=.25,energy=1)
 r.finish(terminal_type='Converged',terminal_step=3,terminal_dt_reported=.3,terminal_force=.25,terminal_energy=1,step_semantics='attempt_count')
 m=json.loads((p/'W4_Q216.json').read_text());l=p/'W4_Q216.csv.gz';assert digest(l)==m['ledger_sha256'];res,lev,rates=inspect_ledger(pd.read_csv(l),m);assert abs(res['T_equilibrium']-.3)<1e-14 and res['accepted_steps']==2 and res['rejected_steps']==1
 print('V43 RECORDER ROUNDTRIP PASS: synthetic accepted/rejected ledger, metadata hash, accumulated clock')
