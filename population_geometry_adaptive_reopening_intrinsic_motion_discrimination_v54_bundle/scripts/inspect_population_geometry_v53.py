#!/usr/bin/env python3
"""Residence and activity discrimination on authenticated v52 derived accepted-step data."""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
EPS=1e-9
FORCE=5e-8
ENERGY=1e-11
MULT=(1,2,5,10,100)
WINDOWS=(1,4,8,10,50,200,1000)
TIMES=(.001,.002,.005,.01,.05,.1,.25,1.)
HIST_CAP=256
PARENT_SHA='45b8d9268a2a72fa2586c9c03f1119120936521c7e0263073637dcdd760eea62'
def sha(x): return hashlib.sha256(x).hexdigest()
def manifest(z, name):
    prefix=name.rsplit('/',1)[0]+'/'
    lines=z.read(name).decode().splitlines(); paths=[]
    for line in lines:
        h,p=line.split(maxsplit=1); p=p.lstrip('*').removeprefix('./')
        if sha(z.read(prefix+p))!=h: raise ValueError('Hash mismatch: '+p)
        paths.append(p)
    if len(set(paths))!=len(paths): raise ValueError('Duplicate manifest entries')
    return len(paths)
def load():
    p=ROOT/'inputs/parent_v52_compact.zip'; raw=p.read_bytes()
    if sha(raw)!=PARENT_SHA: raise ValueError('Wrong parent archive')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        root=next(n.rsplit('/',1)[0] for n in z.namelist() if n.endswith('/COMPACT_SHA256.txt'))
        out=root+'/population_geometry_v52/'
        auth={'parent_compact_sha256':sha(raw),'compact_entries':manifest(z,root+'/COMPACT_SHA256.txt'),'parent_output_entries':manifest(z,out+'output_sha256.txt')}
        d=pd.read_csv(io.BytesIO(z.read(out+'state_summary.csv.gz')),compression='gzip',float_precision='round_trip')
        s=pd.read_csv(io.BytesIO(z.read(out+'terminal_spectrum.csv')),float_precision='round_trip')
        r=json.loads(z.read(out+'run_report.json'))
        auth['parent_output_manifest_sha256']=sha(z.read(out+'output_sha256.txt'))
        assert r['classification']=='LINEAR_DIFFUSION_SURROGATE_ONLY' and r['spectral_samples']==515
        assert len(d)==r['rows']['state_summary'] and set(d.Q)=={216,1269}
    return d,s,auth

def debt(dt,lam):
    g=np.abs(1-lam*dt); ok=g!=0
    l=np.zeros(len(dt)); np.log(g,out=l,where=ok)
    B=np.zeros(len(dt)+1)
    cuts=np.flatnonzero(np.diff(np.r_[False,ok,False]))
    for i,j in zip(cuts[::2],cuts[1::2]):
        p=np.r_[0.,np.cumsum(l[i:j])]
        B[i+1:j+1]=p[1:]-np.minimum.accumulate(p)[1:]
    return B[1:]
def spectral(dt,modes):
    n=len(dt); pos=np.zeros(n,int); opened=pos.copy(); closed=pos.copy()
    total=np.zeros(n); inc=total.copy(); dec=total.copy(); maxb=total.copy(); end=[]
    for lam in modes:
        B=debt(dt,lam); prev=np.r_[0.,B[:-1]]; delta=B-prev
        pos+=B>EPS; opened+=(prev<=EPS)&(B>EPS); closed+=(prev>EPS)&(B<=EPS)
        total+=B; inc+=np.maximum(delta,0); dec+=np.maximum(-delta,0); maxb=np.maximum(maxb,B); end.append(B[-1])
    return dict(pos=pos,opened=opened,closed=closed,total=total,inc=inc,dec=dec,maxb=maxb,end=np.array(end))
def runs(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return list(zip(edges[::2],edges[1::2]))
def selftest():
    dt=np.array([.1,.8,.2,.9,.5]); modes=np.array([0.,2.,4.]); s=spectral(dt,modes)
    B=np.zeros(3); direct=[]
    for t in dt:
        with np.errstate(divide='ignore'): B=np.maximum(0.,B+np.log(np.abs(1-modes*t)))
        direct.append(B.copy())
    D=np.array(direct); delta=np.diff(np.vstack([np.zeros(3),D]),axis=0)
    assert np.allclose(s['total'],D.sum(1)) and np.allclose(s['inc']+s['dec'],abs(delta).sum(1))
    assert runs(np.array([1,1,0,1],bool))==[(0,2),(3,4)]
    print('V53 SELF TEST PASS: reflected spectrum, L1 variation and residence boundaries',flush=True)

def prepare(g,spec):
    g=g.reset_index(drop=True).copy(); n=len(g); dt=g.dt.to_numpy(); t=g.time.to_numpy()
    assert np.array_equal(g.step,np.arange(1,n+1)) and np.all(dt>0) and np.allclose(t,np.cumsum(dt),atol=1e-8,rtol=1e-10)
    assert np.all(np.isfinite(g[['force_pre','force_post','relE']])) and np.all(g[['force_pre','force_post','relE']].to_numpy()>=0)
    modes=spec.lambda_value.to_numpy(); assert len(modes)==515 and np.all(np.diff(modes)>0)
    a=spectral(dt,modes)
    errors={'terminal':float(np.max(abs(a['end']-spec.terminal_debt.to_numpy()))),'sum':float(np.max(abs(a['total']-g.sum_debt))),'max':float(np.max(abs(a['maxb']-g.max_debt))),'count_mismatch':int(np.sum(a['pos']!=g.positive_modes))}
    assert max(errors['terminal'],errors['sum'],errors['max'])<1e-6 and errors['count_mismatch']==0,errors
    g['force_dt_proxy']=g.dt*g.force_pre
    g['relE_abs']=abs(g.relE)
    g['debt_birth']=a['inc'];g['debt_release']=a['dec'];g['debt_variation']=a['inc']+a['dec'];g['opened_modes']=a['opened'];g['closed_modes']=a['closed']
    # Opening transitions are zero-to-positive; may be first opening or reopening.
    return g,errors

def measures(g,i,j):
    # Half-open slice [i,j); includes transitions into first state. Region tested at both endpoints for main control.
    v=g.iloc[i:j]; duration=float(v.dt.sum()); F0=float(v.force_pre.iloc[0]); F1=float(v.force_post.iloc[-1]);
    initial=float(g.sum_debt.iloc[i-1]) if i else 0.
    var=float(v.debt_variation.sum()); net=float(v.sum_debt.iloc[-1]-initial)
    return dict(start_step=i+1,end_step=j,n_steps=j-i,duration=duration,force_start=F0,force_end=F1,force_ratio=F1/F0 if F0 else np.nan,
        force_proxy_path=float(v.force_dt_proxy.sum()),force_proxy_rate=float(v.force_dt_proxy.sum()/duration),relE_activity=float(v.relE_abs.sum()),relE_rate=float(v.relE_abs.sum()/duration),
        debt_start=initial,debt_end=float(v.sum_debt.iloc[-1]),debt_net=net,debt_birth=float(v.debt_birth.sum()),debt_release=float(v.debt_release.sum()),debt_variation=var,debt_rate=var/duration,
        debt_net_fraction=abs(net)/var if var>0 else np.nan,opened_modes=int(v.opened_modes.sum()),closed_modes=int(v.closed_modes.sum()),zero_debt_steps=int((v.positive_modes==0).sum()),positive_debt_steps=int((v.positive_modes>0).sum()),
        start_cycle=int(v.cycle.iloc[0]),end_cycle=int(v.cycle.iloc[-1]),start_age=int(v.age.iloc[0]),end_age=int(v.age.iloc[-1]),cycle_transitions=int(np.count_nonzero(np.diff(v.cycle))),dt_changes=int(np.count_nonzero(np.diff(v.dt))))

def audit(g,q):
    eps=[]; sums=[]; windows=[]; state=[]; occupancy=[]; n=len(g); clock=np.r_[0.,np.cumsum(g.dt.to_numpy())]
    for basis in ('pre','both','post'):
        for m in MULT:
            pre=g.force_pre.to_numpy()<=m*FORCE;post=g.force_post.to_numpy()<=m*FORCE
            mask={'pre':pre,'both':pre&post,'post':post}[basis]&(g.relE.to_numpy()<ENERGY)
            rr=runs(mask); loc=[]
            for k,(i,j) in enumerate(rr,1):
                row=dict(Q=q,basis=basis,force_multiplier=m,episode=k,right_censored=j==n,left_censored=i==0,**measures(g,i,j));eps.append(row);loc.append(row)
            term=loc[-1] if loc and loc[-1]['right_censored'] else None
            sums.append(dict(Q=q,basis=basis,force_multiplier=m,episodes=len(rr),eligible_steps=int(mask.sum()),eligible_duration=float(g.dt[mask].sum()),internal_episodes=sum(not x['right_censored'] for x in loc),terminal_steps=term['n_steps'] if term else 0,terminal_duration=term['duration'] if term else 0.,terminal_debt_variation=term['debt_variation'] if term else np.nan,terminal_opened=term['opened_modes'] if term else np.nan,terminal_closed=term['closed_modes'] if term else np.nan,terminal_force_proxy_rate=term['force_proxy_rate'] if term else np.nan,terminal_debt_rate=term['debt_rate'] if term else np.nan,terminal_zero_steps=term['zero_debt_steps'] if term else np.nan))
            if basis!='both':continue
            # Compare disjoint historical windows with terminal suffix, inside region. Historical windows exclude terminal cycle only? keep disjoint from terminal window, label same episode.
            for typ,targets in [('steps',WINDOWS),('time',TIMES)]:
                for target in targets:
                    ti=(n-int(target)) if typ=='steps' else int(np.searchsorted(clock,clock[-1]-target,side='right')-1)
                    fit=ti>=0 and ti<n and (typ!='time' or clock[-1]-clock[ti]>=target-1e-12)
                    if fit:
                        inside=mask[ti:]; v=g.iloc[ti:]; duration=float(v.dt.sum());
                        occupancy.append(dict(Q=q,force_multiplier=m,window_type=typ,target=target,**measures(g,ti,n),eligible_steps=int(inside.sum()),eligible_step_fraction=float(inside.mean()),eligible_duration=float(v.dt[inside].sum()),eligible_time_fraction=float(v.dt[inside].sum()/duration),region_entries=int(np.count_nonzero(~inside[:-1]&inside[1:])),region_exits=int(np.count_nonzero(inside[:-1]&~inside[1:])),inside_debt_variation=float(v.debt_variation[inside].sum()),inside_opened_modes=int(v.opened_modes[inside].sum()),inside_closed_modes=int(v.closed_modes[inside].sum())))
                    valid=fit and term is not None and ti>=term['start_step']-1
                    if not valid:
                        windows.append(dict(Q=q,force_multiplier=m,window_type=typ,target=target,role='terminal_unavailable',episode=np.nan,same_terminal_episode=np.nan,available_in_stratum=np.nan));continue
                    windows.append(dict(Q=q,force_multiplier=m,window_type=typ,target=target,role='terminal',episode=term['episode'],same_terminal_episode=True,available_in_stratum=np.nan,**measures(g,ti,n)))
                    candidates={False:[],True:[]}
                    for k,(i,j) in enumerate(rr,1):
                        end=min(j,ti); start=i
                        while start<end:
                            stop=start+int(target) if typ=='steps' else int(np.searchsorted(clock,clock[start]+target,side='left'))
                            if stop>end or stop<=start:break
                            candidates[k==term['episode']].append((k,start,stop));start=stop
                    # Uniform chronological rank sampling, independent of force/debt outcomes within eligibility.
                    for same,cc in candidates.items():
                        ix=np.linspace(0,len(cc)-1,min(len(cc),HIST_CAP),dtype=int) if cc else []
                        for ix0 in ix:
                            k,start,stop=cc[ix0]
                            windows.append(dict(Q=q,force_multiplier=m,window_type=typ,target=target,role='historical',episode=k,same_terminal_episode=same,available_in_stratum=len(cc),**measures(g,start,stop)))
            # Residence age per accepted state, only for strict endpoint bands.
            for k,(i,j) in enumerate(rr,1):
                for ix in range(i,j):
                    state.append((q,m,ix+1,k,ix-i+1,clock[ix+1]-clock[i]))
    return eps,sums,windows,state,occupancy

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out-dir',required=True);a=ap.parse_args();out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('Output directory must be empty (avoid stale files)')
    selftest();d,s,auth=load();errors={};ep=[];su=[];win=[];st=[];activity=[];occupancy=[]
    for q,g in d.groupby('Q',sort=True):
        g,e=prepare(g,s[s.Q==q].sort_values('lambda_value'));errors[str(q)]=e
        print(f'Q{q}: {len(g)} accepted steps; authenticated spectral replay {e}',flush=True)
        e,u,w,t,o=audit(g,q);ep+=e;su+=u;win+=w;st+=t;occupancy+=o;activity.append(g[['Q','step','cycle','age','hold_age','time','dt','force_pre','force_post','relE','positive_modes','sum_debt','force_dt_proxy','debt_birth','debt_release','debt_variation','opened_modes','closed_modes']])
    frames={'residence_episodes':pd.DataFrame(ep),'residence_summary':pd.DataFrame(su),'matched_duration_windows':pd.DataFrame(win),'residence_age':pd.DataFrame(st,columns=['Q','force_multiplier','step','episode','residence_steps','residence_time']),'step_activity':pd.concat(activity),'terminal_occupancy_windows':pd.DataFrame(occupancy)}
    # Compare terminal windows to historical windows by identical target and threshold. No significance inference.
    z=frames['matched_duration_windows']; rows=[]
    for key,v in z.groupby(['Q','force_multiplier','window_type','target']):
        term=v[v.role=='terminal'];h=v[v.role=='historical']
        for scope,hist in [('all',h),('prior_episodes',h[h.same_terminal_episode==False]),('same_episode',h[h.same_terminal_episode==True])]:
            r=dict(zip(['Q','force_multiplier','window_type','target'],key),scope=scope,n_historical=len(hist),n_historical_total=int(hist.groupby('same_terminal_episode').available_in_stratum.max().sum()),distinct_episodes=hist.episode.nunique(),terminal_available=len(term)==1)
            for col in ['force_proxy_rate','relE_rate','debt_rate','debt_net_fraction','opened_modes','closed_modes']:
                x=hist[col].dropna();t=float(term[col].iloc[0]) if len(term) else np.nan
                r.update({col+'_terminal':t,col+'_historical_median':float(x.median()) if len(x) else np.nan,col+'_historical_p05':float(x.quantile(.05)) if len(x) else np.nan,col+'_historical_p95':float(x.quantile(.95)) if len(x) else np.nan,col+'_empirical_le':float((x<=t).mean()) if len(x) and np.isfinite(t) else np.nan})
            rows.append(r)
    frames['window_comparison']=pd.DataFrame(rows)
    for name,f in frames.items():
        if name in ('step_activity','residence_age'):f.to_csv(out/(name+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
        else:f.to_csv(out/(name+'.csv'),index=False)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained');sumdf=frames['residence_summary'];
    for q,g in frames['step_activity'].groupby('Q'):
        v=g.tail(1000);x=v.time-v.time.iloc[-1]; lab=f'Q{q}';ax[0,0].plot(x,v.force_pre/FORCE,label=lab);ax[0,1].plot(x,v.debt_variation/v.dt,label=lab,alpha=.8);ax[1,0].plot(x,v.positive_modes,label=lab)
        a0=sumdf[(sumdf.Q==q)&(sumdf.basis=='both')];ax[1,1].plot(a0.force_multiplier,a0.terminal_duration,marker='o',label=lab)
    ax[0,0].axhline(1,color='grey',ls='--');ax[0,0].set_yscale('log');ax[0,1].set_yscale('symlog',linthresh=1);ax[1,1].set_xscale('log')
    for a0,title,x,y in zip(ax.ravel(),['Residual force near termination','Spectral turnover per adaptive time','Positive sampled modes','Terminal residence duration'],['Adaptive time to stop']*3+['Force threshold multiplier'],['F / nominal tolerance','L1 debt variation / dt','Modes','Adaptive time']):a0.set(title=title,xlabel=x,ylabel=y);a0.legend();a0.grid(alpha=.2)
    fig.savefig(out/'residence_activity.png',dpi=150);plt.close(fig)
    limitations=['Residence is a force/relative-energy tolerance region, not a proven geometric basin in field space.','Force times dt is a scalar constrained-flow activity proxy, not a measured displacement; Q renormalization and field geometry are not recovered.','Debt turnover is frozen linear diffusion surrogate activity, not field motion or physical energy. Adaptive time is numerical relaxation time.','Both-endpoint tests use pre/post force and post-update relE; no substep crossing or rejected-trial activity is measured.','All terminal episodes are right-censored by the solver stop. Historical controls are descriptive, dependent, and rank-sampled when more than 256 candidates per stratum; no causal or physical exhaustion certificate.','Time windows overshoot target by at most one accepted update; actual duration reported. No extrapolation beyond termination.']
    primary=sumdf[sumdf.basis=='both']; terminal=frames['residence_episodes'];terminal=terminal[(terminal.basis=='both')&terminal.right_censored]
    report=dict(classification='OBSERVED_SCALAR_RESIDENCE_AND_LINEAR_SURROGATE_ACTIVITY_ONLY',**auth,spectral_replay_errors=errors,rows={k:len(v) for k,v in frames.items()},parameters=dict(force=FORCE,relE=ENERGY,multipliers=MULT,steps=WINDOWS,times=TIMES,historical_cap_per_stratum=HIST_CAP),limitations=limitations)
    def records(f):return json.loads(f.to_json(orient='records',double_precision=15))
    (out/'run_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (out/'scientific_summary.json').write_text(json.dumps(dict(**report,strict_endpoint_summary=records(primary),terminal_episodes=records(terminal)),indent=2,allow_nan=False)+'\n')
    lines=['# Population Geometry v53 — Scientific Report','',report['classification'],'','## Strict endpoint terminal residence','', '| Q | Force multiplier | Steps | Adaptive duration | Debt variation | Openings | Closures | Force proxy rate |','|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in terminal.itertuples():lines.append(f'| {r.Q} | {r.force_multiplier} | {r.n_steps} | {r.duration:.9g} | {r.debt_variation:.9g} | {r.opened_modes} | {r.closed_modes} | {r.force_proxy_rate:.9g} |')
    lines+=['','## Interpretation','A positive debt variation or opening count inside a residence episode demonstrates activity of the sampled surrogate inside the tolerance region. It does not demonstrate physical motion of the field. Force proxy and relative-energy variation characterize observed numerical relaxation; neither proves field exhaustion. Zero debt snapshots are not equivalent to persistent zero debt. Inspect window_comparison.csv for historical support and terminal rate contrasts. Empty support is not evidence of exhaustion.','','## Limitations']+['- '+v for v in limitations]
    (out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(lines)+'\n');(out/'csv_dictionary.json').write_bytes((ROOT/'csv_dictionary.json').read_bytes())
    (out/'output_sha256.txt').write_text(''.join(f'{sha(p.read_bytes())}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'))
    print('V53 COMPLETE',json.dumps(report['rows']),flush=True)
if __name__=='__main__':main()
