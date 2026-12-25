#!/usr/bin/env python3
"""Build a self-contained descriptive report from the V52 CSVs."""
import argparse, hashlib,json
from pathlib import Path
import pandas as pd
def main():
    p=argparse.ArgumentParser();p.add_argument('out');a=p.parse_args();out=Path(a.out)
    c=pd.read_csv(out/'cohort_summary.csv');s=pd.read_csv(out/'suffix_controls.csv');t=pd.read_csv(out/'stop_threshold_controls.csv')
    summaries=[]
    for (tq,sq),g in s.groupby(['target_Q','source_Q']):
        v=g.first_simultaneous_all_modes_zero.dropna()
        summaries.append(dict(target_Q=int(tq),source_Q=int(sq),n=len(g),simultaneous_closed=len(v),all_initial_ever_closed=int(g.first_all_initial_modes_ever_closed.notna().sum()),median_steps=float(v.median()) if len(v) else None,min_steps=int(v.min()) if len(v) else None,max_steps=int(v.max()) if len(v) else None))
    r=json.loads((out/'run_report.json').read_text())
    r['suffix_summary']=summaries
    r['stop_threshold_controls']=json.loads(t.to_json(orient='records'))
    r['primary_cohorts']=json.loads(c[c.cohort.isin(['phase_dt5pct','phase_dt5pct_F2x','phase_dt5pct_F10x','F2x_only'])].to_json(orient='records'))
    (out/'scientific_summary.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    lines=['# Population Geometry V52 — Scientific Report','', 'Classification: LINEAR_DIFFUSION_SURROGATE_ONLY. No solver integration.','', '## Terminal states']
    for d in r['terminal']:
        lines.append(f"- Q{d['Q']}: {d['age']} accepted steps since rejection, hold age {d['hold_age']}, dt {d['dt']:.10g}, cycle dt ratio {d['dt_ratio']:.8g}, {d['positive_modes']} positive modes, joint debt {d['joint_debt']:.9g}.")
    lines+=['','## Matched historical sections','', 'Exact phase means equal age, hold age, and dt ratio; dt within factor 1.05. Force bands use pre-update force. Completed cycles only.']
    for x in r['primary_cohorts']:
        lines.append(f"- Target Q{x['target_Q']}, source Q{x['source_Q']}, {x['cohort']}: n={x['n']}, median positive modes={x['positive_modes_median']}, median joint debt={x['joint_debt_median']}.")
    lines+=['','## Frozen suffix controls','','Transplant terminal debt onto the recorded subsequent accepted dt of up to 32 phase/dt matches per target/source. Selected by dt proximity then force proximity, not by debt outcomes. No feedback or state replay.']
    for x in summaries:
        lines.append(f"- Target Q{x['target_Q']}, source Q{x['source_Q']}: {x['simultaneous_closed']}/{x['n']} simultaneous closures within observed horizon; median={x['median_steps']}, range={x['min_steps']}–{x['max_steps']} steps.")
    lines+=['','## Stop criterion controls','', 'The nominal threshold admits exactly the actual terminal state in each ledger. Relaxed thresholds are descriptive sets of observed states, not alternate trajectories.']
    for x in r['stop_threshold_controls']:
        lines.append(f"- Q{x['Q']}, force multiplier {x['force_multiplier']}: eligible {x['eligible_states']}, internal {x['eligible_internal']}, positive debt {x['positive_debt_states']}.")
    lines+=['','## Limitations','']+['- '+v for v in r['limitations']]+['','The two Q values do not identify a causal configuration effect independently of adaptive phase. Q1269 has very sparse exact-phase near-force matches. Suffix controls cannot establish what continuation of the actual solver would do.']
    (out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(lines)+'\n')
    (out/'output_sha256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'))
if __name__=='__main__':main()
