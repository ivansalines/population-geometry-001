#!/usr/bin/env python3
"""Accepted-clock spectral debt, disjoint rejection cycles. No solver import."""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
EPS=1e-9

def sha(b): return hashlib.sha256(b).hexdigest()
def verify(z, manifest):
    root=manifest.rsplit('/',1)[0]; n=0
    for line in z.read(manifest).decode().splitlines():
        if line.strip():
            h,p=line.split(maxsplit=1); p=p.lstrip('*').removeprefix('./')
            if sha(z.read(root+'/'+p))!=h: raise ValueError(f'Hash mismatch: {p}')
            n+=1
    return n

def load():
    with zipfile.ZipFile(ROOT/'inputs/parent_v50_sendback.zip') as z:
        sm=next(n for n in z.namelist() if n.endswith('/SOURCE_SHA256.txt')); om='population_geometry_v50/output_sha256.txt'
        auth=dict(v50_source=verify(z,sm),v50_output=verify(z,om),v50_manifest_sha256=sha(z.read(om)))
        r=json.loads(z.read('population_geometry_v50/run_report.json')); sp=pd.read_csv(io.BytesIO(z.read('population_geometry_v50/spectral_summary.csv')))
        # Authenticate the separate reference against the exact nested archive, not just a filename.
        with zipfile.ZipFile(io.BytesIO(z.read(sm.rsplit('/',1)[0]+'/inputs/parent_v49_sendback.zip'))) as p:
            ps=next(n for n in p.namelist() if n.endswith('/SOURCE_SHA256.txt'))
            refhash=sha(p.read(ps.rsplit('/',1)[0]+'/inputs/reference_v43a_sendback.zip'))
    ref=ROOT/'inputs/reference_v43a_sendback.zip'
    assert sha(ref.read_bytes())==refhash
    data={}
    with zipfile.ZipFile(ref) as z:
        sm=next(n for n in z.namelist() if n.endswith('/SOURCE_SHA256.txt'));om='population_geometry_v43a/output_sha256.txt'
        assert sha(z.read(om))==r['v43a_manifest_sha256'];auth.update(v43a_source=verify(z,sm),v43a_output=verify(z,om),v43a_manifest_sha256=sha(z.read(om)),reference_zip_sha256=refhash)
        for q in (216,1269):
            k=f'population_geometry_v43a/ledgers/W4_Q{q}';meta=json.loads(z.read(k+'.json'));raw=z.read(k+'.csv.gz');assert sha(raw)==meta['ledger_sha256']
            d=pd.read_csv(io.BytesIO(raw),compression='gzip');assert np.array_equal(d.attempt_index,np.arange(len(d))) and d.iloc[0].dt_used==0 and set(d.accepted.unique())<={0,1}
            a=d[d.accepted==1].reset_index(drop=True);rej=d[(d.accepted==0)&(d.attempt_index>0)]
            assert meta['complete'] and len(a)==meta['accepted_count'] and len(d)-1==meta['attempt_count'] and np.all(a.dt_used>0)
            ix=np.searchsorted(a.attempt_index,rej.attempt_index);assert np.all(ix<len(a));events,first,counts=np.unique(ix,return_index=True,return_counts=True)
            assert np.array_equal(a.backtracks_before_accept.to_numpy()[events],counts)
            dt=a.dt_used.to_numpy();first_dt=rej.dt_used.to_numpy()[first];assert np.allclose(dt[events],first_dt*2.**(-counts),rtol=1e-12,atol=0)
            E=a.energy.to_numpy();F=a.force_pre.to_numpy();loss=np.r_[d.iloc[0].energy,E[:-1]]-E;den=q*F**2*dt;D=np.divide(loss,den,out=np.full_like(loss,np.nan),where=den>0)
            data[q]=dict(dt=dt,F=F,post=a.force_norm.to_numpy(),D=D,events=events,counts=counts,first_dt=first_dt)
    return data,sp,r['named_modes'],auth

def runs(mask):
    e=np.flatnonzero(np.diff(np.r_[False,mask,False]));return e[::2],e[1::2]

def debt(dt,lam):
    gain=np.abs(1-lam*dt);zero=gain==0;log=np.full(len(dt),-np.inf);np.log(gain,out=log,where=~zero)
    B=np.zeros(len(dt)+1)
    for i,j in zip(*runs(~zero)):
        p=np.r_[0.,np.cumsum(log[i:j])];B[i+1:j+1]=p[1:]-np.minimum.accumulate(p)[1:]
    # EPS only classifies closure, never clips the recurrence.
    return log,B

def first_closed(B,start,end):
    x=np.flatnonzero(B[start+1:end+1]<=EPS)
    return int(start+1+x[0]) if len(x) else None

def counterfactual_close(log,initial,first_log):
    # Same subsequent dt, no state or feedback replay. First factor is replaced only.
    x=log.copy();x[0]=first_log
    zero=np.flatnonzero(np.isneginf(x));stop=int(zero[0]) if len(zero) else len(x)
    y=np.flatnonzero(initial+np.cumsum(x[:stop])<=EPS)
    return int(y[0]+1) if len(y) else (stop+1 if stop<len(x) else None)

def analyze(q,d,lam,tag,detail):
    dt,F,post,D,events,counts,first_dt=(d[k] for k in ('dt','F','post','D','events','counts','first_dt'));N=len(dt);t=np.r_[0.,np.cumsum(dt)];log,B=debt(dt,lam);delta=np.diff(B);paid=np.maximum(-delta,0);new=np.maximum(delta,0);rows=[]
    change=np.r_[0.,np.diff(dt)];phase=np.where(change>0,'increase',np.where(change<0,'decrease','hold')).astype('U16');phase[events]='rejection_accept'
    for j,(s,e) in enumerate(zip(events,np.r_[events[1:],N])):
        s,e=int(s),int(e);start=float(B[s]);close=first_closed(B,s,e) if start>EPS else None;cf_gain=abs(1-lam*first_dt[j]);cf_log=float(np.log(cf_gain)) if cf_gain else -np.inf;cf=counterfactual_close(log[s:e],start,cf_log) if start>EPS else None
        prev=int(events[j-1]) if j else 0;peakidx=prev+int(np.argmax(F[prev:s+1]));k=s+int(np.argmax(B[s+1:e+1]));
        p=paid[s:e];a=new[s:e];pclose=p[:close-s] if close is not None else p
        row=dict(Q=q,mode=tag,lambda_value=lam,cycle=j+1,first_accepted_step=s+1,last_accepted_step=e,next_rejection_observed=e<N,rejected_attempts=int(counts[j]),dt_first_rejected=float(first_dt[j]),dt_first_accepted=float(dt[s]),cycle_steps=e-s,cycle_time=float(t[e]-t[s]),debt_before=start,debt_after_first=float(B[s+1]),debt_before_next=float(B[e]),peak_debt_after_event=float(B[k+1]),peak_debt_step=k+1,closed_before_next=close is not None,closure_steps=close-s if close is not None else None,closure_time=float(t[close]-t[s]) if close is not None else None,initial_debt_positive=start>EPS,first_payment=float(p[0]),later_payment=float(p[1:].sum()),new_debt=float(a.sum()),total_payment=float(p.sum()),payment_until_close=float(pclose.sum()) if close is not None else None,first_payment_fraction_until_close=float(p[0]/pclose.sum()) if close is not None and pclose.sum()>EPS else None,first_log_gain=float(log[s]),hypothetical_first_log_gain=cf_log,hypothetical_closure_steps=cf,hypothetical_closed=cf is not None,force_pre_event=float(F[s]),force_post_event=float(post[s]),prior_cycle_force_peak=float(F[peakidx]),prior_cycle_force_peak_step=peakidx+1,force_peak_offset_to_event=peakidx-s,low_D_in_cycle=int(np.sum(D[s:e]<.5)))
        # All debt movements telescope, including exact zero-gain resets.
        assert abs(start+row['new_debt']-row['total_payment']-B[e])<1e-7
        rows.append(row)
    df=pd.DataFrame(rows);positive=df[df.initial_debt_positive];closed=positive[positive.closed_before_next];complete=positive[positive.next_rejection_observed];
    rs,re=runs(B[1:]>EPS);episodes=[]
    if detail:
        for s,e in zip(rs,re):
            # positive after steps s+1..e; closure is next step, if observed.
            k=int(s+np.argmax(B[s+1:e+1]));cl=int(e+1) if e<N else None
            episodes.append(dict(Q=q,mode=tag,lambda_value=lam,first_positive_step=int(s+1),last_positive_step=int(e),closure_step=cl,positive_steps=int(e-s),peak_step=k+1,peak_debt=float(B[k+1]),rejection_events=int(np.sum((events>=s)&(events<(cl if cl is not None else e)))),right_censored=cl is None,positive_time=float(t[e]-t[s])))
    # Distinguish debt before the next rejection (could be newly accrued) from debt never closed.
    summary=dict(Q=q,mode=tag,lambda_value=lam,cycles=len(df),positive_start_cycles=len(positive),closed_cycles=len(closed),complete_positive_cycles=len(complete),complete_unclosed_cycles=int((~complete.closed_before_next).sum()),closed_then_positive_next=int(np.sum(complete.closed_before_next & (complete.debt_before_next>EPS))),median_closure_steps=float(closed.closure_steps.median()) if len(closed) else None,max_closure_steps=int(closed.closure_steps.max()) if len(closed) else None,median_closure_time=float(closed.closure_time.median()) if len(closed) else None,median_initial_debt=float(positive.debt_before.median()) if len(positive) else None,median_first_payment_fraction=float(closed.first_payment_fraction_until_close.median()) if len(closed) else None,immediate_closure_cycles=int(np.sum(closed.closure_steps==1)),hypothetical_closed_cycles=int(positive.hypothetical_closed.sum()),hypothetical_median_closure_steps=float(positive.hypothetical_closure_steps.median()) if positive.hypothetical_closed.any() else None,positive_episodes=len(rs),terminal_debt=float(B[-1]),max_debt=float(B.max()),max_debt_step=int(np.argmax(B)),total_new_debt=float(new.sum()),total_payment=float(paid.sum()),pre_first_event_debt=float(B[events[0]]),positive_debt_fraction=float(np.mean(B[1:]>EPS)),low_D_count=int(np.sum(D<.5)),low_D_with_prior_debt=int(np.sum((D<.5)&(B[:-1]>EPS))))
    phase_rows=[]
    for name in ('rejection_accept','hold','increase','decrease'):
        m=phase==name;phase_rows.append(dict(Q=q,mode=tag,lambda_value=lam,phase=name,steps=int(m.sum()),accrual=float(new[m].sum()),payment=float(paid[m].sum()),payment_fraction=float(paid[m].sum()/paid.sum()) if paid.sum()>EPS else None))
    assert abs(new.sum()-paid.sum()-B[-1])<1e-7
    return summary,rows,episodes,phase_rows,B

def selftest():
    for dt,lam in [(np.array([.1,.8,.2,.9]),3.),(np.array([.5,.9,.5,.1]),2.),(np.ones(8),0.)]:
        log,B=debt(dt,lam);ref=[0.]
        for x in log:ref.append(max(0.,ref[-1]+x))
        assert np.allclose(B,ref,rtol=0,atol=EPS)
    assert counterfactual_close(np.array([1.,-2.,-3.]),2.,0.)==2
    assert counterfactual_close(np.array([1.,-2.,-3.]),2.,-np.inf)==1
    assert counterfactual_close(np.array([1.,-2.]),3.,1.) is None
    assert first_closed(np.array([2.,1.,0.,3.]),0,3)==2
    assert first_closed(np.array([2.,1.,.1]),0,2) is None
    print('V51 SELF TEST PASS: reflected recurrence, exact zeros, closure/censoring, first-factor intervention',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out-dir',required=True);ap.add_argument('--full',action='store_true');args=ap.parse_args();out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True);selftest();data,sp,named,auth=load();modes=np.sort(sp.lambda_value.unique());modes=modes if args.full else np.unique(np.r_[modes[np.linspace(0,len(modes)-1,19).round().astype(int)],[modes[np.argmin(abs(modes-v))] for v in named.values()]]);summary=[];episodes=[];phases=[];curves={};cycle_count=0;cycle_path=out/'cycle_debt.csv.gz';cycle_path.unlink(missing_ok=True)
    for q,d in data.items():
        for lam in modes:
            tag=next((k for k,v in named.items() if np.isclose(lam,v,rtol=1e-13,atol=0)),'sampled_mode');detail=tag!='sampled_mode';s,c,e,p,B=analyze(q,d,lam,tag,detail);summary.append(s);pd.DataFrame(c).to_csv(cycle_path,index=False,mode='a',header=cycle_count==0,compression={'method':'gzip','mtime':0});cycle_count+=len(c);episodes.extend(e);phases.extend(p)
            if tag=='joint_extreme':curves[q]=B
        print(f'Completed Q{q}: {len(modes)} modes, {len(d["events"])} rejection cycles',flush=True)
    tables={'mode_summary':summary,'named_debt_episodes':episodes,'payment_by_phase':phases};
    for k,v in tables.items():pd.DataFrame(v).to_csv(out/(k+'.csv'+('.gz' if k=='cycle_debt' else '')),index=False,compression={'method':'gzip','mtime':0} if k=='cycle_debt' else None)
    # Independent parent maximum-interval replay, for every selected mode.
    sdf=pd.DataFrame(summary);j=sdf.merge(sp[['Q','lambda_value','max_interval_log_gain']],on=['Q','lambda_value'],validate='one_to_one');assert len(j)==len(sdf);maxerr=float(np.max(abs(j.max_debt-j.max_interval_log_gain)));assert maxerr<1e-7
    joint=[s for s in summary if s['mode']=='joint_extreme'];limitations=['Frozen scalar pure-diffusion modes; no actual spatial amplitudes, physical time, or nonlinear feedback.','Debt is reflected log gain since the running minimum, not conserved energy or memory. Closure refers to this diagnostic with tolerance 1e-9.','Cycles are disjoint from first accepted step after a rejection through the step before the next rejection; final cycle right-censored if not closed. A new positive debt after closure is not inherited debt.','Hypothetical first factor uses first rejected dt with all subsequent accepted dt held fixed; not an admissible solver trajectory.','Events and modes are descriptive dependent observations, not independent trials. Finite spectral sample, no all-mode certificate.']
    report={**auth,'classification':'LINEAR_DIFFUSION_SURROGATE_ONLY','full':args.full,'spectral_samples':len(modes),'rows':{**{k:len(v) for k,v in tables.items()},'cycle_debt':cycle_count},'parent_max_debt_replay_abs_error':maxerr,'joint':joint,'limitations':limitations}
    for n in ('run_report.json','scientific_summary.json'):(out/n).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained');pdf=pd.DataFrame(phases)
    for q,d in data.items():
        B=curves[q];ev=d['events'];n=min(1300,len(B)-1);ax[0,0].plot(np.arange(n+1),B[:n+1],label=f'Q{q}');ax[0,1].plot(sdf[sdf.Q==q].lambda_value,sdf[sdf.Q==q].max_debt,label=f'Q{q}');u=sdf[sdf.Q==q];ax[1,0].plot(u.lambda_value,u.median_closure_steps,label=f'Q{q}');v=pdf[(pdf.Q==q)&(pdf['mode']=='joint_extreme')];ax[1,1].plot(v.phase,v.payment_fraction,'o-',label=f'Q{q}')
    for a0,title,x,y in zip(ax.ravel(),['Joint mode: early debt','Maximum debt across sampled spectrum','Median observed closure latency','Joint mode: share of actual debt reduction'],['Accepted step','Diffusion eigenvalue','Diffusion eigenvalue','Step class'],['Log gain debt','Log gain debt','Accepted steps','Fraction']):a0.set(title=title,xlabel=x,ylabel=y);a0.legend();a0.grid(alpha=.2)
    ax[1,1].tick_params(axis='x',labelrotation=15);fig.savefig(out/'cycle_compensation_geometry.png',dpi=150);plt.close(fig)
    (out/'SCIENTIFIC_REPORT.md').write_text('# V51 scientific report\n\n'+'\n'.join(f'- Q{s["Q"]}: positive debt at {s["positive_start_cycles"]} rejection cycles; {s["closed_cycles"]} close; median closure {s["median_closure_steps"]} accepted steps; median first-step share until closure {s["median_first_payment_fraction"]}.' for s in joint)+'\n\n## Payment attribution\n'+'\n'.join(f'- Q{p["Q"]}, {p["phase"]}: share of total payment {p["payment_fraction"]:.8g}.' for p in phases if p['mode']=='joint_extreme')+'\n\n## Cycle exceptions\n'+'\n'.join(f'- Q{s["Q"]}: {s["complete_unclosed_cycles"]} complete positive-start cycles without closure; {s["closed_then_positive_next"]} closed and then had new debt before next rejection; terminal debt {s["terminal_debt"]:.8g}.' for s in joint)+'\n\n## Scope\n'+'\n'.join('- '+x for x in limitations)+'\n')
    (out/'csv_dictionary.json').write_bytes((ROOT/'csv_dictionary.json').read_bytes());(out/'output_sha256.txt').write_text(''.join(f'{sha(p.read_bytes())}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
