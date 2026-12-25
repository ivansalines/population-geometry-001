#!/usr/bin/env python3
"""V52: descriptive terminal-phase matching on authenticated accepted clocks."""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
EPS=1e-9
def sha(x): return hashlib.sha256(x).hexdigest()
def verify(z,m):
    r=m.rsplit('/',1)[0]; n=0
    for line in z.read(m).decode().splitlines():
        if line.strip():
            h,p=line.split(maxsplit=1);p=p.lstrip('*').removeprefix('./')
            if sha(z.read(r+'/'+p))!=h: raise ValueError('Hash mismatch: '+p)
            n+=1
    return n
def load():
    with zipfile.ZipFile(ROOT/'inputs/parent_v51_sendback.zip') as z:
        sm=next(n for n in z.namelist() if n.endswith('/SOURCE_SHA256.txt'))
        om='population_geometry_v51/output_sha256.txt'
        auth=dict(parent_source=verify(z,sm),parent_output=verify(z,om),parent_manifest_sha256=sha(z.read(om)))
        report=json.loads(z.read('population_geometry_v51/run_report.json'))
        assert report['full']
        m=pd.read_csv(io.BytesIO(z.read('population_geometry_v51/mode_summary.csv')))
        raw=z.read(sm.rsplit('/',1)[0]+'/inputs/reference_v43a_sendback.zip')
        assert sha(raw)==report['reference_zip_sha256']
    data={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        sm=next(n for n in z.namelist() if n.endswith('/SOURCE_SHA256.txt'))
        om='population_geometry_v43a/output_sha256.txt'
        assert sha(z.read(om))==report['v43a_manifest_sha256']
        auth.update(reference_source=verify(z,sm),reference_output=verify(z,om),reference_manifest_sha256=sha(z.read(om)))
        for q in (216,1269):
            k=f'population_geometry_v43a/ledgers/W4_Q{q}'
            raw=z.read(k+'.csv.gz');meta=json.loads(z.read(k+'.json'))
            assert sha(raw)==meta['ledger_sha256']
            d=pd.read_csv(io.BytesIO(raw),compression='gzip')
            assert np.array_equal(d.attempt_index,np.arange(len(d)))
            a=d[d.accepted==1].reset_index(drop=True);rej=d[(d.accepted==0)&(d.attempt_index>0)]
            assert meta['complete'] and len(a)==meta['accepted_count'] and len(d)-1==meta['attempt_count']
            dt=a.dt_used.to_numpy(); N=len(dt)
            assert np.all(dt>0)
            events,counts=np.unique(np.searchsorted(a.attempt_index,rej.attempt_index),return_counts=True)
            assert np.array_equal(a.backtracks_before_accept.to_numpy()[events],counts)
            assert np.all(events<N)
            k=np.arange(N); event_id=np.searchsorted(events,k,side='right')-1
            prev=events[np.maximum(event_id,0)]
            age=np.where(event_id>=0,k-prev+1,-1)
            change=np.r_[True,dt[1:]!=dt[:-1]]
            hold_age=k-np.maximum.accumulate(np.where(change,k,0))+1
            ratio=np.where(event_id>=0,dt/dt[prev],np.nan)
            data[q]=dict(dt=dt,F=a.force_pre.to_numpy(),post=a.force_norm.to_numpy(),relE=a.relE.to_numpy(),energy=a.energy.to_numpy(),events=events,cycle=event_id+1,age=age,hold_age=hold_age,ratio=ratio,time=np.cumsum(dt))
    return data,m,auth
def debt(dt,lam):
    g=np.abs(1-lam*dt); zero=g==0; log=np.full(len(dt),-np.inf)
    np.log(g,out=log,where=~zero)
    B=np.zeros(len(dt)+1)
    cuts=np.flatnonzero(np.diff(np.r_[False,~zero,False]))
    for i,j in zip(cuts[::2],cuts[1::2]):
        p=np.r_[0.,np.cumsum(log[i:j])]
        B[i+1:j+1]=p[1:]-np.minimum.accumulate(p)[1:]
    return B[1:]
def summarize(q,d,modes,expected):
    n=len(d['dt']); count=np.zeros(n,dtype=int); total=np.zeros(n); maxb=np.zeros(n)
    first=np.full(n,np.nan); terminal=[]; joint=None
    for lam in modes:
        B=debt(d['dt'],lam); positive=B>EPS
        first[np.isnan(first)&positive]=lam
        count+=positive;total+=B;maxb=np.maximum(maxb,B);terminal.append(B[-1])
        if lam==modes[-1]: joint=B
    terminal=np.array(terminal)
    assert np.max(abs(terminal-expected))<1e-7
    d.update(count=count,total=total,maxb=maxb,first=first,joint=joint,terminal=terminal)
    return float(np.max(abs(terminal-expected)))
def point(q,d,i,**kw):
    return dict(Q=q,step=i+1,cycle=int(d['cycle'][i]),age=int(d['age'][i]),hold_age=int(d['hold_age'][i]),dt=float(d['dt'][i]),dt_ratio=float(d['ratio'][i]),force_pre=float(d['F'][i]),force_post=float(d['post'][i]),relE=float(d['relE'][i]),time=float(d['time'][i]),positive_modes=int(d['count'][i]),sum_debt=float(d['total'][i]),max_debt=float(d['maxb'][i]),lowest_positive_lambda=float(d['first'][i]),joint_debt=float(d['joint'][i]),**kw)
def controls(data):
    terminal=[point(q,d,len(d['dt'])-1) for q,d in data.items()]
    cohorts=[]; matches=[]; suffix=[]
    # Restrict to completed rejection cycles, excluding pre-first-event and terminal cycle.
    for tq,t in zip(data,terminal):
        for sq,d in data.items():
            n=len(d['dt']); valid=(d['cycle']>0)&(d['cycle']<len(d['events']))
            age=valid&(d['age']==t['age'])
            phase=age&(d['hold_age']==t['hold_age'])&np.isclose(d['ratio'],t['dt_ratio'],rtol=1e-10,atol=0)
            dtmatch=np.abs(np.log(d['dt']/t['dt']))<=np.log(1.05)
            force=np.abs(np.log(np.maximum(d['F'],1e-300)/max(t['force_pre'],1e-300)))
            groups={'age_only':age,'phase_exact':phase,'phase_dt5pct':phase&dtmatch,
                    'phase_dt5pct_F2x':phase&dtmatch&(force<=np.log(2)),
                    'phase_dt5pct_F10x':phase&dtmatch&(force<=np.log(10)),
                    'phase_dt5pct_F100x':phase&dtmatch&(force<=np.log(100)),
                    'F2x_only':valid&(force<=np.log(2)),
                    'F10x_only':valid&(force<=np.log(10)),
                    'F100x_only':valid&(force<=np.log(100))}
            for name,mask in groups.items():
                ix=np.flatnonzero(mask); c=d['count'][ix]; j=d['joint'][ix]
                row=dict(target_Q=tq,source_Q=sq,cohort=name,n=len(ix),distinct_cycles=len(np.unique(d['cycle'][ix])))
                for label,v,tar in [('positive_modes',c,t['positive_modes']),('joint_debt',j,t['joint_debt'])]:
                    row.update({label+'_p05':float(np.quantile(v,.05)) if len(v) else np.nan,label+'_median':float(np.median(v)) if len(v) else np.nan,label+'_p95':float(np.quantile(v,.95)) if len(v) else np.nan,label+'_empirical_le':float(np.mean(v<=tar)) if len(v) else np.nan})
                cohorts.append(row)
                if name in ('phase_dt5pct','phase_dt5pct_F10x'):
                    for i in ix: matches.append(point(sq,d,i,target_Q=tq,cohort=name))
            # Controls selected without debt outcomes, by phase, dt and force.
            ix=np.flatnonzero(phase&dtmatch)
            order=np.lexsort((ix,force[ix],np.abs(np.log(d['dt'][ix]/t['dt']))))
            for i in ix[order[:32]]:
                suffix.append((tq,sq,int(i)))
    return terminal,cohorts,matches,suffix
def transplant(data,modes,selected,horizon):
    rows=[]
    for tq,sq,i in selected:
        d=data[sq];initial=data[tq]['terminal'];B=initial.copy();pos=initial>EPS
        closed=np.zeros(len(B),dtype=bool);closed[~pos]=True
        first_all=None;first_each=None
        last=min(i+1+horizon,len(d['dt']))
        for h,dt in enumerate(d['dt'][i+1:last],1):
            with np.errstate(divide='ignore'):
                B=np.maximum(0.,B+np.log(np.abs(1-modes*dt)))
            closed|=B<=EPS
            if first_each is None and np.all(closed): first_each=h
            if first_all is None and np.all(B<=EPS): first_all=h
        rows.append(dict(target_Q=tq,source_Q=sq,source_step=i+1,horizon_observed=last-i-1,initial_positive_modes=int(pos.sum()),initial_modes_ever_closed=int((closed&pos).sum()),first_all_initial_modes_ever_closed=first_each,first_simultaneous_all_modes_zero=first_all,final_positive_modes=int((B>EPS).sum()),final_joint_debt=float(B[-1])))
    return rows
def selftest():
    dt=np.array([.1,.8,.2,.9,.5]);lam=2.
    with np.errstate(divide='ignore'): l=np.log(abs(1-lam*dt))
    a=[0.]
    for x in l:a.append(max(0,a[-1]+x))
    assert np.allclose(debt(dt,lam),a[1:])
    assert np.all(debt(dt,0)==0)
    print('V52 SELF TEST PASS: direct reflected recurrence and zero factor')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out-dir',required=True);ap.add_argument('--horizon',type=int,default=200);a=ap.parse_args();assert a.horizon>0
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);selftest();data,m,auth=load()
    modes=np.sort(m.lambda_value.unique());assert len(modes)==515
    errors={}
    for q,d in data.items():
        exp=m[m.Q==q].sort_values('lambda_value').terminal_debt.to_numpy()
        errors[q]=summarize(q,d,modes,exp)
        print(f'Q{q}: {len(d["dt"])} accepted states, {len(modes)} sampled modes',flush=True)
    t,c,ma,s=controls(data);sr=transplant(data,modes,s,a.horizon)
    spectra=[dict(Q=q,lambda_value=float(lam),terminal_debt=float(B),positive=bool(B>EPS)) for q,d in data.items() for lam,B in zip(modes,d['terminal'])]
    # Per-step summaries retain the entire support for alternative matching.
    for name,rows in [('terminal_states',t),('cohort_summary',c),('matched_sections',ma),('suffix_controls',sr),('terminal_spectrum',spectra)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    frames=[]
    for q,d in data.items():
        frames.append(pd.DataFrame(dict(Q=q,step=np.arange(1,len(d['dt'])+1),cycle=d['cycle'],age=d['age'],hold_age=d['hold_age'],dt=d['dt'],dt_ratio=d['ratio'],force_pre=d['F'],force_post=d['post'],relE=d['relE'],time=d['time'],positive_modes=d['count'],sum_debt=d['total'],max_debt=d['maxb'],lowest_positive_lambda=d['first'],joint_debt=d['joint'])))
    pd.concat(frames).to_csv(out/'state_summary.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    # Explicitly distinguish numerical stopping criterion from debt closure.
    stop=[]
    for q,d in data.items():
        for mult in (1,2,5,10,100):
            mask=(d['F']<=mult*5e-8)&(d['relE']<1e-11)
            ix=np.flatnonzero(mask)
            stop.append(dict(Q=q,force_multiplier=mult,eligible_states=len(ix),eligible_internal=int(np.sum(ix<len(d['dt'])-1)),positive_debt_states=int(np.sum(d['count'][ix]>0)),median_positive_modes=float(np.median(d['count'][ix])) if len(ix) else np.nan,first_eligible_step=int(ix[0]+1) if len(ix) else None))
    pd.DataFrame(stop).to_csv(out/'stop_threshold_controls.csv',index=False)
    limitations=['Frozen diffusion eigenmodes; no spatial fields, nonlinear tangent or physical memory.','Exact age/hold age/relative dt matched within completed cycles; dt within factor 1.05; force within stated multiplicative bands. Cohorts descriptive, not independent samples.','Matching may be sparse near convergence; no extrapolation to missing support.','Suffix transplant freezes observed subsequent dt and does not replay feedback or solver state; simultaneous zero distinct from each initial mode closing at least once.','515 sampled positions, not all eigenmodes. Pre-update force is used for stopping criterion; energy and debt are post-update.']
    r={**auth,'classification':'LINEAR_DIFFUSION_SURROGATE_ONLY','spectral_samples':len(modes),'parent_terminal_max_error':max(errors.values()),'terminal':t,'rows':{'cohorts':len(c),'matched_sections':len(ma),'suffix_controls':len(sr),'state_summary':sum(len(d['dt']) for d in data.values()),'terminal_spectrum':len(spectra)},'suffix_horizon':a.horizon,'limitations':limitations}
    for name in ('run_report.json','scientific_summary.json'):
        (out/name).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for q,d in data.items():
        ax[0,0].plot(modes,d['terminal'],label=f'Q{q}')
        k=np.arange(max(0,len(d['dt'])-250),len(d['dt']))
        ax[0,1].plot(k-len(d['dt'])+1,d['count'][k],label=f'Q{q}')
        v=pd.DataFrame(c);v=v[(v.target_Q==q)&(v.cohort=='phase_dt5pct')]
        ax[1,0].scatter(v.source_Q,v.positive_modes_median,label=f'target Q{q}')
        ax[1,0].scatter([q],[d['count'][-1]],marker='x',s=90)
        ax[1,1].plot(k-len(d['dt'])+1,d['F'][k],label=f'Q{q}')
    ax[1,1].set_yscale('log')
    for aa,title,x,y in zip(ax.ravel(),['Terminal debt spectrum','Last 250 accepted states','Phase/dt cohort medians (x: terminal)','Terminal force'],['Eigenvalue','Step relative to stop','Source Q','Step relative to stop'],['Debt','Positive sampled modes','Positive modes','Pre-update force']):
        aa.set(title=title,xlabel=x,ylabel=y);aa.grid(alpha=.2);aa.legend()
    fig.savefig(out/'terminal_phase_geometry.png',dpi=150);plt.close(fig)
    (out/'SCIENTIFIC_REPORT.md').write_text('# V52 scientific report\n\n'+'\n'.join(f'- Q{x["Q"]}: terminal age {x["age"]}, hold age {x["hold_age"]}, dt {x["dt"]:.9g}, positive modes {x["positive_modes"]}, joint debt {x["joint_debt"]:.9g}.' for x in t)+'\n\n## Scope\n'+'\n'.join('- '+x for x in limitations)+'\n\nCohort counts and quantiles: see cohort_summary.csv. Empty cohorts have undefined quantiles. No physical or causal attribution.\n')
    (out/'csv_dictionary.json').write_bytes((ROOT/'csv_dictionary.json').read_bytes())
    (out/'output_sha256.txt').write_text(''.join(f'{sha(p.read_bytes())}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'))
    print(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':main()
