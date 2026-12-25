#!/usr/bin/env python3
"""V54: authenticated fixed-clock replay and same-state, equal-duration field forks.
All times are numerical relaxation time, not physical soliton time.
"""
import argparse, hashlib, io, json, math, platform, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import toroid_solver_rigorous_par as s
from inspect_population_geometry_v53 import debt, EPS
ROOT=Path(__file__).resolve().parents[1]
FORCE=5e-8; ENERGY=1e-11
QSET=(216,1269)
LIMITATIONS=[
 'Frozen sampled diffusion debt is a deterministic clock functional, not a measured physical mode amplitude.',
 'The replay fixes accepted dt from the reference; rejected trials leave rho unchanged. No counterfactual adaptive feedback is inferred.',
 'Field displacement is measured for the constrained numerical gradient flow, not physical time evolution.',
 'The original energy diagnostic uses centered gradients, unlike the conservative functional derivative. Energy monotonicity is diagnostic, not an exact variational identity.',
 'Floors and renormalization are applied at every substep. Forks are prescribed-clock trajectories, not the original adaptive solver.',
 'Common macro endpoints match elapsed numerical time, not accepted-update counts. Finer substeps are a sensitivity test, not a certified continuum solution.',
 'No time beyond reference stop is claimed; exhaustion is not established by finite persistence or a small residual.'
]
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def manifest(z,n):
    root=n.rsplit('/',1)[0]+'/'
    entries=z.read(n).decode().splitlines(); paths=[]
    for line in entries:
        h,p=line.split(maxsplit=1);p=p.lstrip('*').removeprefix('./')
        if sha(z.read(root+p))!=h:raise ValueError('Manifest mismatch: '+root+p)
        paths.append(p)
    if len(set(paths))!=len(paths):raise ValueError('Duplicate manifest path')
    return len(paths),sha(z.read(n))
def csvz(z,n):return pd.read_csv(io.BytesIO(z.read(n)),compression='gzip' if n.endswith('.gz') else None,float_precision='round_trip')
def load():
    base=ROOT/'inputs'; a={}; meta={}; auth={}
    with zipfile.ZipFile(base/'reference_v43a_sendback.zip') as z:
        r='population_geometry_v43a/'; auth['v43a_entries'],auth['v43a_manifest_sha256']=manifest(z,r+'output_sha256.txt')
        assert auth['v43a_manifest_sha256']=='08da6d7b9bcf2eae1a9ecb7acb3d4f5ea3e9d35d5e3f9f0fad3631f1a1d38241'
        raw=z.read(r+'protocol.json');pr=json.loads(raw);ph=sha(raw)
        assert sha((ROOT/'scripts/toroid_solver_rigorous_par.py').read_bytes())==pr['original_solver_sha256']
        assert sha((ROOT/'scripts/toroid_solver_rigorous_par_instrumented.py').read_bytes())==pr['instrumented_solver_sha256']
        assert pr['grid']==[s.NR,s.NZ] and pr['domain']==[s.R_min,s.R_max,s.Z_max] and pr['potential']==[s.m2,s.g,s.h]
        for q in QSET:
            k=r+f'ledgers/W4_Q{q}';m=json.loads(z.read(k+'.json'));d=csvz(z,k+'.csv.gz')
            assert m['complete'] and m['protocol_sha256']==ph and m['ledger_sha256']==sha(z.read(k+'.csv.gz')) and m['Winding']==4
            assert np.array_equal(d.attempt_index,np.arange(len(d))) and len(d)-1==m['attempt_count']
            v=d[d.accepted==1].reset_index(drop=True);assert len(v)==m['accepted_count'] and np.all(v.dt_used>0)
            a[q]=v;meta[q]=m
    with zipfile.ZipFile(base/'parent_v53_sendback.zip') as z:
        r='population_geometry_v53/'; auth['v53_entries'],auth['v53_manifest_sha256']=manifest(z,r+'output_sha256.txt')
        p=json.loads(z.read(r+'run_report.json'));assert p['classification']=='OBSERVED_SCALAR_RESIDENCE_AND_LINEAR_SURROGATE_ACTIVITY_ONLY'
        hist=csvz(z,r+'step_activity.csv.gz');episodes=csvz(z,r+'residence_episodes.csv')
        assert len(hist)==p['rows']['step_activity'] and set(hist.Q)==set(QSET)
    specfile=base/'terminal_spectrum_v52.csv'; mfile=base/'v52_output_sha256.txt'
    assert sha(mfile.read_bytes())==p['parent_output_manifest_sha256']
    hs={line.split(maxsplit=1)[1]:line.split(maxsplit=1)[0] for line in mfile.read_text().splitlines()}
    assert sha(specfile.read_bytes())==hs['terminal_spectrum.csv']
    spec=pd.read_csv(specfile,float_precision='round_trip');auth['v52_manifest_sha256']=sha(mfile.read_bytes())
    return a,meta,pr,hist,episodes,spec,auth

def increment(B,dt,modes):
    with np.errstate(divide='ignore'):return np.maximum(0.,B+np.log(np.abs(1.-modes*dt)))

def ledger_case(q,a,h,e,sp):
    h=h[h.Q==q].reset_index(drop=True);sp=sp[sp.Q==q].sort_values('lambda_value');modes=sp.lambda_value.to_numpy();n=len(a)
    assert len(h)==n and np.array_equal(h.step,np.arange(1,n+1)) and len(modes)==515 and np.all(np.diff(modes)>0)
    # V52 parsed the ledger with pandas default precision; preserve its clock for the surrogate,
    # but use original round-trip dt for the nonlinear field replay.
    errs={}
    for u,v in [('dt','dt_used'),('force_pre','force_pre'),('force_post','force_norm'),('relE','relE')]:
        x=h[u].to_numpy();y=a[v].to_numpy();errs[u]=float(np.max(abs(x-y)))
        assert np.allclose(x,y,rtol=2e-10,atol=2e-15), (q,u,errs[u])
    r=e[(e.Q==q)&(e.basis=='both')&(e.force_multiplier==2)&(e.right_censored==True)]
    assert len(r)==1 and int(r.end_step.iloc[0])==n
    start=int(r.start_step.iloc[0])-1; ix=np.arange(start,n+1)
    D=np.zeros((len(ix),len(modes))); dt=h.dt.to_numpy()
    for j,l in enumerate(modes):
        b=debt(dt,l);D[:,j]=b[ix-1] if start else np.r_[0.,b]
    assert np.max(abs(D[-1]-sp.terminal_debt.to_numpy()))<1e-6
    pos=D>EPS; opened=(~pos[:-1])&pos[1:];closed=pos[:-1]&(~pos[1:]); total=D.sum(1)
    assert np.array_equal(pos[1:].sum(1),h.positive_modes.iloc[start:])
    assert np.array_equal(opened.sum(1),h.opened_modes.iloc[start:]) and np.array_equal(closed.sum(1),h.closed_modes.iloc[start:])
    assert np.allclose(total[1:],h.sum_debt.iloc[start:],atol=1e-6,rtol=1e-10)
    events=[]; rows=[]; states={start:D[0].copy()}
    for k in range(start,n):
        j=k-start;pre=D[j];post=D[j+1];old=dt[k-1] if k else dt[k]
        held=increment(pre,old,modes);actual=increment(pre,dt[k],modes)
        predicted=(~pos[j])&(actual>EPS);heldopen=(~pos[j])&(held>EPS)
        assert np.array_equal(predicted,opened[j])
        o=int(opened[j].sum());c=int(closed[j].sum())
        if o:events.append(k);states[k]=pre.copy()
        rows.append(dict(Q=q,step=k+1,dt=float(dt[k]),previous_dt=float(old),dt_ratio=float(dt[k]/old),force_pre=float(h.force_pre.iloc[k]),force_post=float(h.force_post.iloc[k]),positive_before=int(pos[j].sum()),positive_after=int(pos[j+1].sum()),opened=o,closed=c,predicted_opened=int(predicted.sum()),held_previous_opened=int(heldopen.sum()),opening_lambda_min=float(modes[opened[j]].min()) if o else np.nan,opening_lambda_max=float(modes[opened[j]].max()) if o else np.nan,stability_boundary_lambda=2./dt[k],debt_before=float(total[j]),debt_after=float(total[j+1]),held_previous_debt=float(held.sum())))
    # Start of zero interval: useful independent checkpoint before any reopening.
    zeros=np.flatnonzero((pos[:-1].sum(1)>0)&(pos[1:].sum(1)==0))
    if len(zeros):
        j=int(zeros[-1])+1;k=start+j
        if k<n:states[k]=D[j].copy()
    return modes,start,events,states,pd.DataFrame(rows),errs

def norm(v,q):return float(np.sqrt(s.integrate_axisym(v*v)/q))
def ip(u,v,q):return float(s.integrate_axisym(u*v)/q)
def field(r):
    ge=s.functional_derivative(r);lam=s.compute_lambda(r,ge);F=-ge+lam*r
    f=float(np.sqrt(s.integrate_axisym(F**2)/(s.integrate_axisym(r**2)+1e-30)))
    return F,f,lam,ge

def update(r,F,dt,q):
    # Identical operation ordering to original solver.
    return s.normalize_to_Q(s.tiny_floor(r+dt*F),q)
def measured_update(r,F,dt,q):
    raw=r+dt*F;floored=s.tiny_floor(raw);p=s.normalize_to_Q(floored,q)
    return p,norm(p-r,q),norm(floored-raw,q),norm(p-floored,q),norm(p-raw,q),norm(raw-r,q)

def jvp(r,v,ge,lam):
    dg=-s.laplacian_axisym_conservative(v)+(s.n**2)*v/(s.RR**2)+(s.m2-2*s.g*r+3*s.h*r*r)*v
    den=s.integrate_axisym(r*r)+1e-30
    dl=(s.integrate_axisym(v*ge+r*dg)-2*lam*s.integrate_axisym(r*v))/den
    return -dg+dl*r+lam*v

def direction(u,v,q):
    x=norm(u,q)*norm(v,q)
    return float(np.clip(ip(u,v,q)/x,-1.,1.)) if x else np.nan

def verify_replay(q,a,m,states,out):
    s.n=4;r=s.normalize_to_Q(s.tiny_floor(s.gaussian_ring()),float(q));n=len(a)
    if sha(np.ascontiguousarray(r).tobytes())!=m['initial_state_sha256']:
        raise RuntimeError('Initial field hash differs; use reference numerical environment')
    keys=set(states)|{n}; found={};F,f,lam,ge=field(r); maxf=0.;maxlam=0.;maxe=0.; minf=float('inf');dt=a.dt_used.to_numpy();ef=a.force_pre.to_numpy();el=a.lambda_pre.to_numpy();ee=a.energy.to_numpy();post=a.force_norm.to_numpy()
    def fail(k,why,expected,actual):
        dump(out/'replay_failure.json',dict(Q=q,accepted_state=k,reason=why,expected=float(expected),actual=float(actual)))
        raise RuntimeError(f'Q{q} reference replay mismatch at state {k}: {why}: {expected} versus {actual}')
    for k in range(n):
        # Force/lagrange parity for every accepted update, energy parity at checkpoints and terminal suffix.
        df=abs(f-ef[k]);dl=abs(lam-el[k]);maxf=max(maxf,df);maxlam=max(maxlam,dl);minf=min(minf,f)
        if df>1e-12+1e-7*abs(ef[k]):fail(k,'force_pre',ef[k],f)
        if dl>1e-11+1e-9*abs(el[k]):fail(k,'lambda_pre',el[k],lam)
        if k in keys:found[k]=r.copy()
        if k in keys or k>=min(keys):
            if k:
                E=float(s.compute_energy(r));de=abs(E-ee[k-1]);maxe=max(maxe,de)
                if de>1e-10+1e-10*abs(ee[k-1]):fail(k,'energy',ee[k-1],E)
        r=update(r,F,float(dt[k]),float(q));F,f,lam,ge=field(r)
        if abs(f-post[k])>1e-12+1e-7*abs(post[k]):fail(k+1,'force_post',post[k],f)
        if (k+1)%10000==0:print(f'Q{q} reference accepted replay {k+1}/{n}, F={f:.9g}',flush=True)
    E=float(s.compute_energy(r));maxe=max(maxe,abs(E-ee[-1]));
    if abs(E-ee[-1])>1e-10+1e-10*abs(ee[-1]):fail(n,'terminal_energy',ee[-1],E)
    found[n]=r.copy();assert set(found)==keys
    stats=dict(Q=q,accepted=n,initial_hash_match=True,max_force_pre_abs_error=maxf,max_lambda_pre_abs_error=maxlam,max_checked_energy_abs_error=maxe,terminal_force=f,terminal_energy=E,terminal_Q=float(s.compute_Q(r)),terminal_field_sha256=sha(np.ascontiguousarray(r).tobytes()),checkpoint_states=sorted(found))
    # Store only selected full fields, not every state.
    np.savez_compressed(out/'reference_checkpoints.npz',**{f'state_{k}':v for k,v in found.items()});dump(out/'replay_parity.json',stats)
    return found,stats

def nsub(policy,dt,previous,lammax):
    if policy=='observed':return 1
    if policy=='hold_previous_cap':return max(1,math.ceil(dt/previous-1e-13))
    if policy=='safe_sampled_cap':return max(1,math.ceil(dt*lammax-1e-13)) # dt*lambda_max <= 1
    return int(policy.split('_')[1])
POLICIES=('observed','hold_previous_cap','safe_sampled_cap','subdivide_2','subdivide_4','subdivide_8')

def fork(q,a,k,r0,B0,modes,policy,baseline=None):
    dt=a.dt_used.to_numpy();prev=float(dt[k-1]) if k else float(dt[k]);r=r0.copy();B=B0.copy();F,f,lam,ge=field(r)
    E=float(s.compute_energy(r));q0=float(q);T=0.;rows=[];ends=[];cum=0.;proxy=0.;maxq=0.;energy0=E; f0=f
    for i in range(k,len(dt)):
        H=float(dt[i]);ns=nsub(policy,H,prev,modes[-1]);h=H/ns;rstart=r;Fstart=F;fstart=f;Estart=E;Bstart=B.copy();path=rawpath=fl=ren=cor=fp=0.;opened=closed=0;turnover=0.;eup=0;maxrise=0.;maxforce=f;minforce=f;residence=True;max_charge_error=0.
        for j in range(ns):
            p,d,fd,rd,cd,rw=measured_update(r,F,h,q0); path+=d;rawpath+=rw;fl+=fd;ren+=rd;cor+=cd;fp+=h*f
            Bn=increment(B,h,modes);opened+=int(np.sum((B<=EPS)&(Bn>EPS)));closed+=int(np.sum((B>EPS)&(Bn<=EPS)));turnover+=float(np.abs(Bn-B).sum());B=Bn
            En=float(s.compute_energy(p));Fp,fn,lp,gp=field(p)
            if not np.all(np.isfinite(p)) or not np.isfinite(En+fn):raise FloatingPointError(f'Q{q} {policy} nonfinite at macro step {i+1}')
            dE=En-E;maxrise=max(maxrise,dE);eup+=int(dE>64*np.finfo(float).eps*max(1.,abs(E)));rel=abs(dE)/(abs(E)+1e-30)
            residence &= (f<2*FORCE and fn<2*FORCE and rel<ENERGY);maxforce=max(maxforce,fn);minforce=min(minforce,fn)
            max_charge_error=max(max_charge_error,abs(float(s.compute_Q(p))-q0)/q0)
            r,F,f,lam,ge,E=p,Fp,fn,lp,gp,En
        T+=H;cum+=path;proxy+=fp;maxq=max(maxq,max_charge_error)
        refdist=0. if baseline is None else norm(r-baseline[i-k],q0)
        rows.append(dict(Q=q,start_state=k,policy=policy,step=i+1,elapsed=T,macro_dt=H,substeps=ns,sub_dt=h,force_start=fstart,force_end=f,force_max=maxforce,force_min=minforce,force_log_rate=float(np.log(f/fstart)/H) if f>0 and fstart>0 else np.nan,force_direction_cos=direction(Fstart,F,q0),path=path,net_macro=norm(r-rstart,q0),raw_path=rawpath,force_proxy=fp,floor_path=fl,renorm_path=ren,correction_path=cor,cumulative_path=cum,net_from_start=norm(r-r0,q0),distance_to_observed=refdist,energy_start=Estart,energy_end=E,energy_increase_count=eup,max_energy_increase=maxrise,max_charge_relative_error=max_charge_error,strict_residence_all_substeps=bool(residence),debt_start=float(Bstart.sum()),debt_end=float(B.sum()),debt_positive=int((B>EPS).sum()),debt_openings=opened,debt_closures=closed,debt_variation=turnover))
        if baseline is None:ends.append(r.copy())
    frame=pd.DataFrame(rows);last=frame.iloc[-1]
    summary=dict(Q=q,start_state=k,policy=policy,macro_steps=len(frame),substeps=int(frame.substeps.sum()),elapsed=T,initial_force=f0,terminal_force=f,terminal_force_ratio=f/f0 if f0 else np.nan,path=cum,net_displacement=norm(r-r0,q0),distance_to_observed=float(last.distance_to_observed),max_distance_to_observed=float(frame.distance_to_observed.max()),force_proxy=proxy,path_over_proxy=cum/proxy if proxy else np.nan,correction_path=float(frame.correction_path.sum()),floor_path=float(frame.floor_path.sum()),renorm_path=float(frame.renorm_path.sum()),max_force=float(frame.force_max.max()),min_force=float(frame.force_min.min()),energy_change=E-energy0,energy_increase_count=int(frame.energy_increase_count.sum()),max_energy_increase=float(frame.max_energy_increase.max()),max_charge_relative_error=maxq,strict_residence_macro_fraction=float(frame.strict_residence_all_substeps.mean()),debt_openings=int(frame.debt_openings.sum()),debt_closures=int(frame.debt_closures.sum()),debt_variation=float(frame.debt_variation.sum()),terminal_debt=float(B.sum()),terminal_positive_modes=int((B>EPS).sum()))
    return frame,summary,ends,r

def field_case(q,a,m,modes,states,out):
    found,stats=verify_replay(q,a,m,states,out);macro=[]; summaries=[];diag=[];conv=[];finals={};q0=float(q)
    for k,B0 in sorted(states.items()):
        r=found[k];F,f,lam,ge=field(r);J=jvp(r,F,ge,lam);fn2=ip(F,F,q0)
        diag.append(dict(Q=q,start_state=k,force=f,lambda_multiplier=float(lam),energy=float(s.compute_energy(r)),charge=float(s.compute_Q(r)),tangency_ip=ip(r,F,q0),instantaneous_log_force_rate=ip(F,J,q0)/fn2 if fn2 else np.nan,jvp_relative_norm=norm(J,q0)/f if f else np.nan,initial_debt=float(B0.sum()),initial_positive_modes=int((B0>EPS).sum())))
        base=None;term={};ss={}
        for policy in POLICIES:
            df,su,ends,rf=fork(q,a,k,r,B0,modes,policy,base)
            if policy=='observed':
                base=ends
                if not np.array_equal(rf,found[len(a)]):raise RuntimeError('Observed branch did not recover forced reference terminal field')
            macro.append(df);summaries.append(su);term[policy]=rf;ss[policy]=su;finals[f'state_{k}_{policy}']=rf
            print(f'Q{q} start={k} {policy}: substeps={su["substeps"]}, path={su["path"]:.9g}, final F={su["terminal_force"]:.9g}, opened={su["debt_openings"]}',flush=True)
        for coarse,fine in [('observed','subdivide_2'),('subdivide_2','subdivide_4'),('subdivide_4','subdivide_8')]:
            conv.append(dict(Q=q,start_state=k,coarse=coarse,fine=fine,endpoint_distance=norm(term[coarse]-term[fine],q0),path_abs_difference=abs(ss[coarse]['path']-ss[fine]['path']),force_abs_difference=abs(ss[coarse]['terminal_force']-ss[fine]['terminal_force'])))
    frames={'field_macro_steps':pd.concat(macro,ignore_index=True),'field_fork_summary':pd.DataFrame(summaries),'checkpoint_diagnostics':pd.DataFrame(diag),'subdivision_convergence':pd.DataFrame(conv)}
    # First macro at each checkpoint: local equal-duration fork, including event starts.
    frames['checkpoint_first_macro']=frames['field_macro_steps'][lambda d:d.step==d.start_state+1].copy()
    for name,v in frames.items():v.to_csv(out/(name+'.csv'),index=False)
    np.savez_compressed(out/'fork_terminal_fields.npz',**finals)
    return frames,stats

def records(df):return json.loads(df.to_json(orient='records',double_precision=15))
def plot(out,q,ld,frames):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained');x=ld.step
    ax[0,0].plot(x,ld.positive_after,label='observed positive');ax[0,0].scatter(x[ld.opened>0],ld.positive_after[ld.opened>0],label='opening',s=18);ax[0,0].set_ylabel('positive sampled modes');ax[0,1].plot(x,ld.force_pre/FORCE,label='pre');ax[0,1].plot(x,ld.force_post/FORCE,label='post');ax[0,1].set_ylabel('force / tolerance')
    if frames:
        df=frames['field_macro_steps'];k=df.start_state.min()
        for p,g in df[df.start_state==k].groupby('policy'):
            ax[1,0].plot(g.elapsed,g.force_end/FORCE,label=p);ax[1,1].plot(g.elapsed,g.cumulative_path,label=p)
        ax[1,0].set(xlabel='elapsed numerical time',ylabel='force / tolerance');ax[1,1].set(xlabel='elapsed numerical time',ylabel='relative field path')
    else:
        ax[1,0].plot(x,ld.dt,label='dt');ax[1,0].set_ylabel('accepted dt');ax[1,1].plot(x,ld.debt_after,label='observed debt');ax[1,1].plot(x,ld.held_previous_debt,label='one-step hold');ax[1,1].set_ylabel('sampled debt')
    for v in ax.ravel():v.grid(alpha=.2);v.legend(fontsize=8)
    fig.suptitle(f'W4 Q{q} — clock and constrained field discrimination');fig.savefig(out/'reopening_discrimination.png',dpi=150);plt.close(fig)

def selftest():
    s.n=4;q=216.;r=s.normalize_to_Q(s.tiny_floor(s.gaussian_ring()),q);rr=r.copy();F,f,lam,ge=field(r)
    v=F/f;J=jvp(r,v,ge,lam);eps=1e-6;fd=(field(r+eps*v)[0]-field(r-eps*v)[0])/(2*eps)
    err=norm(J-fd,q)/max(norm(J,q),1e-30);assert err<1e-6,err
    for i in range(3):rr=update(rr,field(rr)[0],1e-4,q)
    original=s.relax_constrained_aggressive(q,dt_init=1e-4,max_steps=3,tol_rel_E=0,tol_force=0,report_every=10000)
    assert np.array_equal(rr,original),'forced replay differs from original short run'
    p,d,fl,ren,cor,raw=measured_update(r,F,1e-4,q);assert np.array_equal(p,update(r,F,1e-4,q)) and abs(d-raw)<=cor+1e-14
    modes=np.array([0.,1000.,2000.]);B=np.zeros(3);assert np.sum(increment(B,.0011,modes)>EPS)==1 and not np.any(increment(B,.0009,modes)>EPS)
    dummy=pd.DataFrame({'dt_used':[1e-4,2e-4,1e-4]});a,sm,ends,rf=fork(int(q),dummy,0,r,B,modes,'observed');b,sm2,_,rf2=fork(int(q),dummy,0,r,B,modes,'subdivide_4',ends);assert np.isclose(sm['elapsed'],sm2['elapsed']) and sm2['substeps']==4*sm['substeps'] and sm2['max_charge_relative_error']<1e-12
    # Exercise the full forced replay authentication on a short constructed ledger.
    tmp=r.copy();rows=[]
    for i in range(3):
        Ft,ft,lt,_=field(tmp);tmp=update(tmp,Ft,1e-4,q);post=field(tmp)[1]
        rows.append(dict(dt_used=1e-4,force_pre=ft,force_norm=post,lambda_pre=lt,energy=float(s.compute_energy(tmp))))
    with tempfile.TemporaryDirectory() as d:
        fnd,stats=verify_replay(int(q),pd.DataFrame(rows),{'initial_state_sha256':sha(np.ascontiguousarray(r).tobytes())},{0:B,1:B},Path(d))
        assert np.array_equal(fnd[3],tmp) and stats['max_force_pre_abs_error']==0.0
    print('V54 SELF TEST PASS: original short replay parity, normalized displacement, analytic JVP relative error',err,'equal-time fork, threshold, checkpoint replay',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',default='population_geometry_v54');p.add_argument('--q',type=int,choices=QSET,action='append');p.add_argument('--ledger-only',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--check-initial',action='store_true',help='authenticate initial fields only, no full replay');args=p.parse_args();selftest()
    if args.self_test:return
    aa,mm,pr,h,e,sp,auth=load();selected=sorted(set(args.q or QSET),reverse=True)
    if args.check_initial:
        s.n=4;ok=True
        for q in selected:
            r=s.normalize_to_Q(s.tiny_floor(s.gaussian_ring()),float(q));actual=sha(np.ascontiguousarray(r).tobytes());expected=mm[q]['initial_state_sha256'];match=actual==expected;ok &= match
            print(f'Q{q} initial field SHA match={match} expected={expected} actual={actual} numpy={np.__version__}',flush=True)
        if not ok:raise RuntimeError('Initial field hash differs; reproduce reference Python/NumPy/platform before field audit')
        return
    root=Path(args.out_dir);root.mkdir(parents=True,exist_ok=True)
    for q in selected:
        out=root/f'W4_Q{q}';out.mkdir(exist_ok=True)
        if any(out.iterdir()):raise FileExistsError(f'{out} not empty; use new output directory to avoid mixing runs')
        modes,start,events,states,ld,errors=ledger_case(q,aa[q],h,e,sp);ld.to_csv(out/'opening_attribution.csv',index=False)
        print(f'Q{q} terminal residence start state {start}; openings at updates {[k+1 for k in events]}; checkpoints {sorted(states)}',flush=True)
        frames=None;stats=None
        if not args.ledger_only:frames,stats=field_case(q,aa[q],mm[q],modes,states,out)
        plot(out,q,ld,frames)
        ev=records(ld[ld.opened>0]);rep=dict(Q=q,Winding=4,classification='CLOCK_SURROGATE_ATTRIBUTION_ONLY' if args.ledger_only else 'AUTHENTICATED_CONSTRAINED_NUMERICAL_FLOW_FORKS_ONLY',**auth,reference_protocol=pr,environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__),v53_reference_scalar_max_errors=errors,terminal_residence_start_state=start,checkpoint_states=sorted(states),opening_events=ev,replay_parity=stats,limitations=LIMITATIONS,rows={'opening_attribution':len(ld),**({name:len(df) for name,df in frames.items()} if frames else {})})
        dump(out/'run_report.json',rep);summary=dict(**rep,field_forks=records(frames['field_fork_summary']) if frames else [],checkpoint_diagnostics=records(frames['checkpoint_diagnostics']) if frames else [],subdivision_convergence=records(frames['subdivision_convergence']) if frames else [],checkpoint_first_macro=records(frames['checkpoint_first_macro']) if frames else [])
        dump(out/'scientific_summary.json',summary)
        lines=['# Population Geometry v54 — Scientific Report',rep['classification'],f'W4 Q{q}; terminal residence begins after accepted state {start}.','', '## Observed opening attribution','| Update | dt | Observed openings | Previous-dt one-step openings |','|---:|---:|---:|---:|']
        for v in ev:lines.append(f'| {v["step"]} | {v["dt"]:.10g} | {v["opened"]} | {v["held_previous_opened"]} |')
        if not ev:lines.append('No opening in this terminal residence.')
        if frames:
            lines+=['','## Same-state equal-duration field forks','| Start state | Policy | Path | Final force | Difference to observed | Openings |','|---:|---|---:|---:|---:|---:|']
            for v in summary['field_forks']:lines.append(f'| {v["start_state"]} | {v["policy"]} | {v["path"]:.9g} | {v["terminal_force"]:.9g} | {v["distance_to_observed"]:.9g} | {v["debt_openings"]} |')
        else:lines+=['','Field replay not executed.']
        lines+=['','## Limitations']+['- '+v for v in LIMITATIONS];(out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(lines)+'\n');(out/'csv_dictionary.json').write_bytes((ROOT/'csv_dictionary.json').read_bytes());(out/'output_sha256.txt').write_text(''.join(f'{sha(v.read_bytes())}  {v.name}\n' for v in sorted(out.iterdir()) if v.is_file() and v.name!='output_sha256.txt'))
        print('V54 COMPLETE',q,rep['classification'],rep['rows'],flush=True)
if __name__=='__main__':main()
