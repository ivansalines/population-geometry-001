#!/usr/bin/env python3
"""Instrumented replay of supplied solver. Historical identity is not presumed."""
import argparse, csv, gzip, hashlib, json, math, os, platform, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
import toroid_solver_rigorous_par as original
import toroid_solver_rigorous_par_instrumented as solver
from inspect_population_geometry_v43 import inspect_ledger, sha

ROOT=Path(__file__).resolve().parents[1]
KEY=['Winding','Numberline_Q']
COLS=['attempt_index','accepted','dt_used','force_norm','energy','force_pre','lambda_pre','relE','trial_energy','backtracks_before_accept']

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def state_diagnostics(mod,rho):
    ge=mod.functional_derivative(rho); lam=mod.compute_lambda(rho,ge); F=-ge+lam*rho
    return float(np.sqrt(mod.integrate_axisym(F**2)/(mod.integrate_axisym(rho**2)+1e-30))),float(lam)

def state_force(mod,rho):
    return state_diagnostics(mod,rho)[0]

class Observer:
    # The next outer-loop force is exactly the accepted state's force. Delay its
    # row until then; only one additional force evaluation, at termination.
    def __init__(self,path):
        self.path=path; self.tmp=path.with_suffix(path.suffix+'.partial')
        if path.exists() or self.tmp.exists(): raise FileExistsError(path)
        self.file=gzip.open(self.tmp,'xt',newline='',compresslevel=3);self.writer=csv.writer(self.file);self.writer.writerow(COLS)
        self.attempts=0;self.accepted=0;self.pending=None;self.initialized=False;self.terminal=None
    def start(self,rho,E):
        self.initial_state_sha256=hashlib.sha256(np.ascontiguousarray(rho).tobytes()).hexdigest()
    def pre_state(self,F,E,lam):
        if not self.initialized:
            self.writer.writerow([0,0,0,F,E,F,lam,'','','']);self.initialized=True
        if self.pending is not None:
            idx,dt,en,rel,pre,oldlam,back=self.pending
            assert en==E
            self.writer.writerow([idx,1,dt,F,en,pre,oldlam,rel,en,back]);self.pending=None
        self.F=F;self.E=E;self.lam=lam
    def reject(self,dt,trial):
        assert self.pending is None
        self.attempts+=1;self.writer.writerow([self.attempts,0,dt,self.F,self.E,self.F,self.lam,'',trial,''])
    def accept(self,dt,E,rel,F,lam,back):
        assert self.pending is None
        self.attempts+=1;self.accepted+=1;self.pending=(self.attempts,dt,E,rel,F,lam,back)
    def stop(self,typ,count,dt,F,E,reason):
        assert count==self.accepted
        self.terminal=dict(terminal_type=typ,terminal_step=count,terminal_dt_reported=float(dt),historical_terminal_force_pre=float(F),terminal_energy=float(E),termination_reason=reason)
    def finish(self,rho):
        assert self.terminal is not None
        F,lam=state_diagnostics(solver,rho);E=float(solver.compute_energy(rho));self.pre_state(F,E,lam)
        self.file.close();os.replace(self.tmp,self.path)
        return dict(**self.terminal,terminal_force=F,terminal_Q=float(solver.compute_Q(rho)),attempt_count=self.attempts,accepted_count=self.accepted,complete=True,step_semantics='accepted_count',dt_semantics='accepted_update_size',initial_state_sha256=self.initial_state_sha256,ledger_sha256=sha(self.path))
    def abort(self):
        self.file.close()

def protocol(args):
    return dict(initialization='gaussian_ring_then_floor_and_normalize; no continuation',grid=[solver.NR,solver.NZ],domain=[solver.R_min,solver.R_max,solver.Z_max],potential=[solver.m2,solver.g,solver.h],dt_init=args.dt_init,dt_min=args.dt_min,dt_max=args.dt_max,max_steps=args.max_steps,report_every=args.report_every,tol_rel_E=args.tol_rel_E,tol_force=args.tol_force,numpy=np.__version__,python=platform.python_version(),original_solver_sha256=sha(ROOT/'scripts/toroid_solver_rigorous_par.py'),instrumented_solver_sha256=sha(ROOT/'scripts/toroid_solver_rigorous_par_instrumented.py'))

def run_case(w,q,kwargs,root,protocol_hash):
    solver.n=int(w); stem=f'W{w}_Q{q}'; out=root/(stem+'.csv.gz'); meta=root/(stem+'.json')
    if meta.exists():
        m=json.loads(meta.read_text()); assert m['protocol_sha256']==protocol_hash and m['ledger_sha256']==sha(out);return m
    obs=Observer(out); t=time.monotonic()
    try:
        rho=solver.relax_constrained_aggressive(float(q),observer=obs,**kwargs)
        m=obs.finish(rho)
    except BaseException:
        obs.abort();raise
    m.update(Winding=int(w),Numberline_Q=int(q),force_gate=kwargs['tol_force'],protocol_sha256=protocol_hash,solver_sha256=sha(ROOT/'scripts/toroid_solver_rigorous_par.py'),wall_seconds=time.monotonic()-t)
    dump(meta,m); print('CASE',stem,m['terminal_type'],'accepted',m['accepted_count'],'attempts',m['attempt_count'],flush=True);return m

def verify_parent():
    base=ROOT/'inputs'; manifest=base/'output_sha256.txt'; p=json.loads((ROOT/'provenance.json').read_text()); assert sha(manifest)==p['parent_v43_manifest_sha256']
    for line in manifest.read_text().splitlines():
        h,name=line.split(maxsplit=1);assert sha(base/name.lstrip('*').removeprefix('./'))==h
    assert sha(ROOT/'scripts/toroid_solver_rigorous_par.py')==p['original_solver_sha256']
    assert sha(ROOT/'scripts/toroid_solver_rigorous_par_instrumented.py')==p['instrumented_solver_sha256']
    return pd.read_csv(base/'selected_cases.csv'),pd.read_csv(base/'selected_pairs.csv')

def audit(out,cases,pairs,ph,pr):
    clocks=[];levels=[];rates=[];lookup={};missing=[];gates=[]
    for _,v in cases.iterrows():
        w,q=int(v.Winding),int(v.Numberline_Q);stem=f'W{w}_Q{q}'; mp=out/'ledgers'/(stem+'.json'); lp=out/'ledgers'/(stem+'.csv.gz'); ident=dict(Winding=w,Numberline_Q=q)
        if not mp.exists():missing.append(dict(**ident,reason='missing_complete_ledger'));continue
        m=json.loads(mp.read_text());assert m['protocol_sha256']==ph and m['ledger_sha256']==sha(lp) and m['complete'] is True
        frame=pd.read_csv(lp)
        if m['accepted_count']==0:
            missing.append(dict(**ident,reason='zero_accepted_updates_'+m['terminal_type']));continue
        r,l,g=inspect_ledger(frame,m)
        # Original log uses force before the final update, not force at the final state.
        match=m['terminal_type']==v.Type and m['terminal_step']==v.Step and all(np.isclose(m[k],v[c],rtol=5e-6,atol=5e-12) for k,c in [('terminal_dt_reported','dt'),('historical_terminal_force_pre','||F||'),('terminal_energy','E'),('terminal_Q','Q')])
        row=dict(**ident,**r,terminal_type=m['terminal_type'],termination_reason=m['termination_reason'],archive_terminal_match=bool(match),historical_force_pre=m['historical_terminal_force_pre'],force_post=m['terminal_force'],reported_dt=m['terminal_dt_reported'],archived_steps=int(v.Step),archived_dt=v['dt'],archived_energy=v.E,archived_force=v['||F||'],terminal_Q=m['terminal_Q'],wall_seconds=m['wall_seconds'])
        # Original mixed-time stopping gate and post-state force gate are distinct.
        acc=frame[frame.accepted==1]; T=np.cumsum(acc.dt_used.to_numpy(float));
        for gate,good in [('original_joint_gate',(acc.force_pre<pr['tol_force']) & (acc.relE<pr['tol_rel_E'])),('post_force_and_step_energy_gate',(acc.force_norm<pr['tol_force']) & (acc.relE<pr['tol_rel_E']))]:
            good=np.asarray(good);hit=np.flatnonzero(good);bad=np.flatnonzero(~good);sust=bad[-1]+1 if len(bad) else 0
            gates.append(dict(**ident,gate=gate,first_sampled_T=float(T[hit[0]]) if len(hit) else np.nan,sustained_to_stop_T=float(T[sust]) if sust<len(T) else np.nan,terminal_satisfies=bool(good[-1])))
        clocks.append(row);lookup[w,q]=row; levels.extend(dict(**ident,**x) for x in l);rates.extend(dict(**ident,**x) for x in g)
    comparisons=[]
    for p in pairs.itertuples():
        a=lookup.get((p.Winding,p.Q_low_side));b=lookup.get((p.Winding,p.Q_high_side));r=dict(pair_id=p.pair_id,Winding=p.Winding,Q_low_side=p.Q_low_side,Q_high_side=p.Q_high_side,stratum=p.stratum,status='missing_ledger')
        if a and b:
            r['status']='nonconverged_endpoint'
            if a['terminal_type']==b['terminal_type']=='Converged':
                n=a['accepted_steps']/b['accepted_steps'];d=a['mean_dt']/b['mean_dt'];t=a['T_equilibrium']/b['T_equilibrium'];match=a['archive_terminal_match'] and b['archive_terminal_match'];r.update(status='archive_terminal_match' if match else 'new_protocol_only',accepted_ratio=n,mean_dt_ratio=d,time_ratio=t,identity_residual=abs(t-n*d),more_steps_less_time=bool((n>1 and t<1) or (n<1 and t>1)),low_more_steps_less_time=bool(n>1 and t<1),archived_proxy_ratio=p.product_ratio)
        comparisons.append(r)
    for name,rows,empty in [('ledger_clock',clocks,KEY),('force_crossings',levels,KEY),('relaxation_rates',rates,KEY),('pair_clock_comparison',comparisons,['pair_id']),('missing_cases',missing,KEY+['reason']),('joint_gate_crossings',gates,KEY+['gate'])]:
        pd.DataFrame(rows,columns=None if rows else empty).to_csv(out/(name+'.csv'),index=False)
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',completed=len(clocks),archive_terminal_matches=sum(x['archive_terminal_match'] for x in clocks),converged=sum(x['terminal_type']=='Converged' for x in clocks),paired_converged=sum(x['status'] in ('archive_terminal_match','new_protocol_only') for x in comparisons),paired_archive_terminal_matches=sum(x['status']=='archive_terminal_match' for x in comparisons),inversions_new_replays=sum(x.get('more_steps_less_time',False) for x in comparisons),inversions_archive_terminal_matches=sum(x['status']=='archive_terminal_match' and x.get('more_steps_less_time',False) for x in comparisons),limitations=['Supplied source has n=1 CLI; external historical launch protocol not established. Set n explicitly and use fresh Gaussian initial conditions.','Terminal agreement is diagnostic, not proof of trajectory identity.','Flow clock, not physical soliton time. Q is normalized each update. Force is projected stationarity residual.','Energy diagnostic central differences and conservative functional derivative are distinct discrete stencils. No exact discrete energy-gradient identity asserted.','Original stop gate preserved; logged force refers to pre-update state; post-update force separately measured.'])
    dump(out/'scientific_summary.json',report);(out/'SCIENTIFIC_REPORT.md').write_text('# v43a replay results\n\n'+ '\n'.join(f'- {k}: {v}' for k,v in report.items())+'\n')
    files=sorted(x for x in out.rglob('*') if x.is_file() and x.name!='output_sha256.txt');(out/'output_sha256.txt').write_text(''.join(f'{sha(x)}  {x.relative_to(out)}\n' for x in files));print(json.dumps(report,indent=2))

def selftest():
    # Real solver on original grid, truncated horizon, not a population result.
    with tempfile.TemporaryDirectory() as td:
        for case,kwargs in [('short',dict(dt_init=.005,dt_max=.005,max_steps=60,tol_force=0,tol_rel_E=0,report_every=1000)),('convergence_branch',dict(dt_init=.0001,max_steps=2,tol_force=1e9,tol_rel_E=1e9,report_every=1000)),('stiffness_branch',dict(dt_init=1e-8,dt_min=1e-7,max_steps=2,report_every=1000))]:
            original.n=solver.n=4; root=Path(td); obs=Observer(root/(case+'.csv.gz')); a=original.relax_constrained_aggressive(216,**kwargs);b=solver.relax_constrained_aggressive(216,observer=obs,**kwargs);m=obs.finish(b);assert np.array_equal(a,b);f=pd.read_csv(obs.path)
            if m['accepted_count']:
                r,_,_=inspect_ledger(f,dict(m,force_gate=5e-8));assert r['T_termination']==math.fsum(f.loc[f.accepted==1,'dt_used']); assert m['terminal_force']==state_force(solver,b)
            else: assert len(f)==1 and m['terminal_type']=='Stiffness'
            print('PARITY PASS',case,'accepted',m['accepted_count'],'attempts',m['attempt_count'], 'terminal',m['terminal_type'])
    print('V43A SELF TEST PASS')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',default='population_geometry_v43a');p.add_argument('--all',action='store_true');p.add_argument('--pair-id',action='append');p.add_argument('--self-test',action='store_true');p.add_argument('--dt-init',type=float,default=1e-4);p.add_argument('--dt-min',type=float,default=1e-7);p.add_argument('--dt-max',type=float,default=5e-3);p.add_argument('--max-steps',type=int,default=1000000);p.add_argument('--report-every',type=int,default=500);p.add_argument('--tol-rel-E',dest='tol_rel_E',type=float,default=1e-11);p.add_argument('--tol-force',type=float,default=5e-8);args=p.parse_args()
    cases,pairs=verify_parent()
    if args.self_test:selftest();return
    assert 0<args.dt_min<=args.dt_init<=args.dt_max and args.max_steps>0 and args.report_every>0 and args.tol_rel_E>0 and args.tol_force>0
    chosen=pairs if args.all else (pairs[pairs.pair_id.isin(args.pair_id)] if args.pair_id else pairs[pairs.stratum=='historical_example'])
    if len(chosen)==0 or (args.pair_id and not set(args.pair_id)<=set(chosen.pair_id)):p.error('unknown/empty pair selection')
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True);(out/'ledgers').mkdir(exist_ok=True);pr=protocol(args); protocol_file=out/'protocol.json'
    if protocol_file.exists():assert json.loads(protocol_file.read_text())==pr,'protocol changed; use a new output directory'
    else:dump(protocol_file,pr)
    ph=sha(protocol_file);kwargs={k:pr[k] for k in ('dt_init','dt_min','dt_max','max_steps','report_every','tol_rel_E','tol_force')}
    for w,q in sorted({(int(p.Winding),int(q)) for p in chosen.itertuples() for q in (p.Q_low_side,p.Q_high_side)}):run_case(w,q,kwargs,out/'ledgers',ph)
    audit(out,cases,pairs,ph,pr)
if __name__=='__main__':main()
