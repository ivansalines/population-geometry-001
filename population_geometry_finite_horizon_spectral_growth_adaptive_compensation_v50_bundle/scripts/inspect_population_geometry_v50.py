#!/usr/bin/env python3
"""Frozen diffusion modes along archived accepted dt schedules. No solver import."""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh_tridiagonal
ROOT=Path(__file__).resolve().parents[1]
H=(1,10,50,100,250,500,1000)
def sha(b): return hashlib.sha256(b).hexdigest()
def verify(z,m):
    n=0
    for line in z.read(m).decode().splitlines():
        if line.strip():
            h,p=line.split(maxsplit=1); p=p.lstrip('*').removeprefix('./')
            assert sha(z.read(m.rsplit('/',1)[0]+'/'+p))==h,(m,p);n+=1
    return n
def load():
    with zipfile.ZipFile(ROOT/'inputs/parent_v49_sendback.zip') as z:
        sm=next(n for n in z.namelist() if n.endswith('/SOURCE_SHA256.txt'));om='population_geometry_v49/output_sha256.txt'; root=sm.rsplit('/',1)[0]
        auth=dict(v49_source=verify(z,sm),v49_output=verify(z,om),v49_manifest_sha256=sha(z.read(om)))
        sp=pd.read_csv(io.BytesIO(z.read('population_geometry_v49/diffusion_spectrum.csv'))).query('grid==400').iloc[0];ref=z.read(root+'/inputs/reference_v43a_sendback.zip');report=json.loads(z.read('population_geometry_v49/run_report.json'))
    data={}
    with zipfile.ZipFile(io.BytesIO(ref)) as z:
        sm=next(n for n in z.namelist() if n.endswith('/SOURCE_SHA256.txt'));om='population_geometry_v43a/output_sha256.txt';assert sha(z.read(om))==report['v43a_manifest_sha256'];auth.update(v43a_source=verify(z,sm),v43a_output=verify(z,om),v43a_manifest_sha256=sha(z.read(om)))
        for q in (216,1269):
            k=f'population_geometry_v43a/ledgers/W4_Q{q}';meta=json.loads(z.read(k+'.json'));raw=z.read(k+'.csv.gz');assert sha(raw)==meta['ledger_sha256'];d=pd.read_csv(io.BytesIO(raw),compression='gzip');assert np.array_equal(d.attempt_index,np.arange(len(d))) and d.iloc[0].dt_used==0 and set(d.accepted.unique())<={0,1};a=d[d.accepted==1].reset_index(drop=True);rej=d[(d.accepted==0)&(d.attempt_index>0)];assert meta['complete'] and len(a)==meta['accepted_count'] and len(d)-1==meta['attempt_count'] and np.all(a.dt_used>0);data[q]=(d,a,rej)
    return sp,data,auth
def spectrum(sp):
    R=np.linspace(.2,20,400);half=(R[1:]+R[:-1])/2/float(sp.dR)**2;diag=np.zeros(400);diag[:-1]+=half/R[:-1];diag[1:]+=half/R[1:];r=eigh_tridiagonal(diag,-half/np.sqrt(R[:-1]*R[1:]),eigvals_only=True);r[0]=0;z=4*np.sin(np.pi*np.arange(400)/800)**2/float(sp.dZ)**2;assert np.allclose([r[-1],z[-1],r[-1]+z[-1]],[sp.lambda_R_max,sp.lambda_Z_max,sp.lambda_joint_max],rtol=1e-12);return r,z
def logs(dt,lam):
    g=np.abs(1-lam*dt);zero=g==0;l=np.zeros_like(g);np.log(g,out=l,where=~zero);return l,zero,g
def runs(mask):
    e=np.flatnonzero(np.diff(np.r_[False,mask,False]));return e[::2],e[1::2]
def stats(dt,lam,horizons=H):
    l,zero,g=logs(dt,lam);p=np.r_[0.,np.cumsum(l)];zc=np.r_[0,np.cumsum(zero)];best=0.;bi=bj=0
    for a,b in zip(*runs(~zero)):
        t=p[a:b+1];v=t-np.minimum.accumulate(t);j=int(np.argmax(v))
        if v[j]>best:best=float(v[j]);bi=a+int(np.argmin(t[:j+1]));bj=a+j
    rs,re=runs(g>1);longest=int(max(re-rs)) if len(rs) else 0;rows=[]
    for h in horizons:
        if h>len(dt):continue
        v=p[h:]-p[:-h];ok=(zc[h:]-zc[:-h])==0;v=np.where(ok,v,-np.inf);k=int(np.argmax(v));rows.append(dict(horizon_steps=h,windows=len(v),positive_fraction=float(np.mean(v>1e-10)),max_log_gain=float(v[k]),max_start_step=k+1,max_end_step=k+h,zero_product_windows=int((~ok).sum())))
    return dict(mean_log_gain=float(l.mean()) if not zero.any() else -np.inf,zero_factors=int(zero.sum()),max_interval_log_gain=best,max_interval_start_step=bi+1 if bj>bi else 0,max_interval_end_step=bj,max_interval_steps=bj-bi,longest_amplifying_run=longest),rows
def controls(dt,seed,reps):
    rng=np.random.default_rng(seed);yield 'original',0,dt;yield 'reversed',0,dt[::-1];yield 'constant_mean',0,np.full(len(dt),dt.mean());blocks=[dt[k:k+50] for k in range(0,len(dt),50)]
    for j in range(reps):yield 'iid_permutation',j,rng.permutation(dt);yield 'block50_permutation',j,np.concatenate([blocks[k] for k in rng.permutation(len(blocks))])
def events(q,d,a,rej,lam,tag):
    dt=a.dt_used.to_numpy();l,zero,g=logs(dt,lam);p=np.r_[0.,np.cumsum(l)];zc=np.r_[0,np.cumsum(zero)];ix=np.searchsorted(a.attempt_index.to_numpy(),rej.attempt_index.to_numpy());assert np.all(ix<len(a));unique,counts=np.unique(ix,return_counts=True);multiplicity=dict(zip(unique,counts));isevent=np.zeros(len(a),bool);isevent[unique]=True;pre=a.force_pre.to_numpy();post=a.force_norm.to_numpy();E=a.energy.to_numpy();loss=np.r_[d.iloc[0].energy,E[:-1]]-E;denom=q*pre**2*dt;D=np.divide(loss,denom,out=np.full_like(loss,np.nan),where=denom>0);rows=[];summary=[];assoc=[]
    for h in (10,50,100,250,500):
        k=unique[(unique>=h)&(unique+h<=len(a))];b=np.where(zc[k]-zc[k-h]==0,p[k]-p[k-h],-np.inf);c=np.where(zc[k+h]-zc[k]==0,p[k+h]-p[k],-np.inf)
        for i,x,y in zip(k,b,c):rows.append(dict(Q=q,mode=tag,lambda_value=lam,horizon_steps=h,accepted_step=i+1,rejected_attempts=multiplicity[i],dt_previous=dt[i-1],dt_accepted=dt[i],force_pre=pre[i],force_post=post[i],D=D[i],before_log_gain=x,after_log_gain=y,combined_log_gain=x+y))
        summary.append(dict(Q=q,mode=tag,lambda_value=lam,horizon_steps=h,events=len(k),median_before=float(np.median(b)),median_after=float(np.median(c)),before_positive_fraction=float(np.mean(b>1e-10)),after_positive_fraction=float(np.mean(c>1e-10)),combined_positive_fraction=float(np.mean(b+c>1e-10)),median_dt_ratio=float(np.median(dt[k]/dt[k-1]))))
        k=np.arange(h,len(a));v=np.where(zc[k]-zc[k-h]==0,p[k]-p[k-h],-np.inf);dec=np.minimum(9,k*10//len(a))
        for j in range(10):
            for pos in (False,True):
                s=k[(dec==j)&((v>1e-10)==pos)];n=len(s)
                if n:assoc.append(dict(Q=q,mode=tag,lambda_value=lam,horizon_steps=h,step_decile=j,prior_positive=pos,count=n,rejection_event_count=int(isevent[s].sum()),low_D_count=int(np.sum(D[s]<.5)),force_doubling_count=int(np.sum(post[s]>2*pre[s]))))
    return rows,summary,assoc
def selftest():
    for dt,lam in [(np.array([.1,.8,.2,.9]),3.),(np.array([.5,.9,.5,.1]),2.),(np.ones(8),0.)]:
        s,rr=stats(dt,lam,(1,2,3));g=abs(1-dt*lam);brute=max([1.]+[np.prod(g[i:j]) for i in range(len(g)) for j in range(i+1,len(g)+1)]);assert np.isclose(s['max_interval_log_gain'],np.log(brute))
        for row in rr:
            h=row['horizon_steps'];v=np.array([np.prod(g[i:i+h]) for i in range(len(g)-h+1)]);assert np.isclose(row['positive_fraction'],np.mean(v>1+1e-10));assert np.isclose(row['max_log_gain'],np.log(v.max())) if v.max()>0 else np.isneginf(row['max_log_gain'])
    print('V50 SELF TEST PASS: direct products, max interval, zero factors, neutral mode',flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out-dir',required=True);ap.add_argument('--full',action='store_true');args=ap.parse_args();out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True);selftest();sp,data,auth=load();r,z=spectrum(sp);ev=np.sort((r[:,None]+z[None,:]).ravel());np.savez_compressed(out/'diffusion_eigenvalues.npz',radial=r,axial=z);named={'axial_extreme':z[-1],'radial_extreme':r[-1],'joint_extreme':ev[-1]}
    def sample(n):
        t=np.linspace(0,ev[-1],n);i=np.searchsorted(ev,t).clip(1,len(ev)-1);i=np.where(abs(ev[i]-t)<abs(ev[i-1]-t),i,i-1);return np.unique(np.r_[ev[i],list(named.values())])
    def tag(lam):return next((k for k,v in named.items() if lam==v),'sampled_mode')
    modes=sample(513 if args.full else 65);reps=8 if args.full else 3;ss=[];hw=[];cs=[];ch=[];er=[];es=[];aa=[];ls=[]
    for q,(d,a,rej) in data.items():
        dt=a.dt_used.to_numpy();ls.append(dict(Q=q,accepted=len(a),rejected=len(rej),time=float(dt.sum()),mean_dt=float(dt.mean()),min_dt=float(dt.min()),max_dt=float(dt.max())))
        for lam in modes:
            s,rows=stats(dt,lam);common=dict(Q=q,mode=tag(lam),lambda_value=lam,lambda_fraction=lam/ev[-1]);ss.append({**common,**s});hw.extend({**common,**x} for x in rows)
        peak=max((x for x in ss if x['Q']==q),key=lambda x:x['max_interval_log_gain'])['lambda_value'];cm=np.unique(np.r_[sample(17 if args.full else 9),peak]);sorted_dt=np.sort(dt)
        for typ,j,seq in controls(dt,20261209+q,reps):
            if typ!='constant_mean':assert np.array_equal(np.sort(seq),sorted_dt)
            for lam in cm:
                s,rows=stats(seq,lam);common=dict(Q=q,mode=tag(lam),lambda_value=lam,control=typ,replicate=j);cs.append({**common,**s});ch.extend({**common,**x} for x in rows)
        for name,lam in named.items():
            x,y,w=events(q,d,a,rej,lam,name);er+=x;es+=y;aa+=w
        print(f'Completed Q{q}: {len(modes)} spectral samples; {len(cm)} control modes',flush=True)
    tables={'spectral_summary':ss,'horizon_windows':hw,'order_controls':cs,'control_windows':ch,'rejection_events':er,'rejection_summary':es,'force_associations':aa,'ledger_summary':ls}
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    sdf=pd.DataFrame(ss);cdf=pd.DataFrame(cs);edf=pd.DataFrame(es);hdf=pd.DataFrame(hw);report={**auth,'classification':'LINEAR_DIFFUSION_SURROGATE_ONLY','full':args.full,'spectral_samples':len(modes),'discrete_eigenmode_count':len(ev),'shuffle_replicates':reps,'rows':{k:len(v) for k,v in tables.items()},'named_modes':named,'limitations':['Frozen pure diffusion eigenmodes; no spatial fields, nonlinear tangent, floor or feedback replay.','Finite spectral sample: no certified maximum over all 160000 eigenmodes.','Log gains are natural logarithms; exact zeros imply minus infinity.','Permutation controls preserve dt multiset, not force, energy or an admissible adaptive trajectory.','Event windows overlap; descriptive association only; no significance or causal attribution.','Accepted-step clock is numerical, not physical.']}
    report['joint']={str(q):{'original':cdf[(cdf.Q==q)&(cdf['mode']=='joint_extreme')&(cdf.control=='original')].iloc[0][['mean_log_gain','max_interval_log_gain','longest_amplifying_run']].to_dict(),'permutation_median_max_log_gain':float(cdf[(cdf.Q==q)&(cdf['mode']=='joint_extreme')&(cdf.control=='iid_permutation')].max_interval_log_gain.median()),'block50_median_max_log_gain':float(cdf[(cdf.Q==q)&(cdf['mode']=='joint_extreme')&(cdf.control=='block50_permutation')].max_interval_log_gain.median())} for q in data}
    report['spectral_peak']={str(q):sdf[sdf.Q==q].sort_values('max_interval_log_gain').iloc[-1][['lambda_value','mean_log_gain','max_interval_log_gain','max_interval_steps']].to_dict() for q in data}
    for name in ('run_report.json','scientific_summary.json'):(out/name).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for q in data:
        t=sdf[sdf.Q==q];ax[0,0].plot(t.lambda_fraction,t.mean_log_gain,label=f'Q{q}');ax[0,1].plot(t.lambda_fraction,t.max_interval_log_gain,label=f'Q{q}');t=hdf[(hdf.Q==q)&(hdf['mode']=='joint_extreme')];ax[1,0].plot(t.horizon_steps,t.positive_fraction,label=f'Q{q}');t=edf[(edf.Q==q)&(edf['mode']=='joint_extreme')];ax[1,1].plot(t.horizon_steps,t.median_before,'-o',label=f'Q{q} before');ax[1,1].plot(t.horizon_steps,t.median_after,'--o',label=f'Q{q} after')
    for a0,title,x,y in zip(ax.ravel(),['Global mean log gain','Maximum contiguous log gain','Joint mode: amplifying windows','Rejection-aligned joint mode'],['lambda / lambda max','lambda / lambda max','Accepted steps','Accepted steps'],['log gain / step','log gain','Fraction','Median log gain']):a0.set(title=title,xlabel=x,ylabel=y);a0.legend();a0.grid(alpha=.2)
    ax[1,0].set_xscale('log');ax[1,1].set_xscale('log');fig.savefig(out/'finite_horizon_geometry.png',dpi=150);plt.close(fig)
    (out/'SCIENTIFIC_REPORT.md').write_text('# V50 scientific report\n\n'+'\n'.join(f'- Q{q}: joint maximum log gain {v["original"]["max_interval_log_gain"]:.8g}; iid permutation median {v["permutation_median_max_log_gain"]:.8g}; block-50 median {v["block50_median_max_log_gain"]:.8g}.' for q,v in report['joint'].items())+'\n\n## Scope\n'+'\n'.join('- '+s for s in report['limitations'])+'\n');(out/'csv_dictionary.json').write_bytes((ROOT/'csv_dictionary.json').read_bytes());(out/'output_sha256.txt').write_text(''.join(f'{sha(p.read_bytes())}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
