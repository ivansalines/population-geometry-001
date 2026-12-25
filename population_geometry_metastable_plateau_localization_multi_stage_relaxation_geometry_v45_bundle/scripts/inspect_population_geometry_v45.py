#!/usr/bin/env python3
"""Localize residence in equal-energy-progress windows. Read archived logs only."""
import argparse, csv, gzip, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'inputs/parent_v44'; S=ROOT/'inputs/v44_source'
sys.path.insert(0,str(S/'scripts'))
import inspect_population_geometry_v44 as v44
PARENT='bab26791f74ee502ae1170d289ee1ef5e925f226d073c760ea14849e16b08230'
STAGES=np.array([0,.5,.9,.99,.999,.9999,1.])
WIDTHS=(.01,.02,.05)
END=.999
STRIDE=.005

def first_cross(x,p):
    return np.searchsorted(x,p,side='left')

def landmarks(k,E,t,lo,hi,elo,ehi,levels,exact=False):
    """Monotone printed energies. Possible/certain crossings bracket true index.
    Exact reference uses actual accepted state nodes; sparse interpolation is estimate only.
    p=1 is TERMINATION, not earliest equality with final printed energy.
    """
    drop=E[0]-E[-1]
    if drop<=0 or np.any(elo[1:]>ehi[:-1]):raise ValueError('invalid energy progression')
    x=np.maximum.accumulate((E[0]-E)/drop)
    a=np.asarray(levels); target=(1-a)*E[0]+a*E[-1]
    idx=np.minimum(first_cross(x,a),len(k)-1)
    # Conservative possible/certain target comparison, via monotone envelopes of rounded bins.
    # A possible earlier crossing or a certain later crossing remains valid under monotonicity.
    tl=(1-a)*elo[0]+a*elo[-1]; th=(1-a)*ehi[0]+a*ehi[-1]
    ip=np.minimum(np.searchsorted(-np.minimum.accumulate(elo),-th),len(k)-1)
    ic=np.minimum(np.searchsorted(-np.minimum.accumulate(ehi),-tl),len(k)-1)
    left=np.maximum(0,ip-1); right=ic
    prev=np.maximum(0,idx-1)
    frac=np.clip((E[prev]-target)/np.maximum(E[prev]-E[idx],1e-300),0,1)
    se=k[prev]+frac*(k[idx]-k[prev]);te=t[prev]+frac*(t[idx]-t[prev])
    if exact:
        left=idx.copy();right=idx.copy();se=k[idx].astype(float);te=t[idx].copy()
    for mask,i in ((a==0,0),(a==1,len(k)-1)):
        left[mask]=right[mask]=i;se[mask]=k[i];te[mask]=t[i]
    return dict(p=a,left=left,right=right,k_est=se,T_est=te,k_lo=k[left],k_hi=k[right],T_lo=lo[left],T_hi=hi[right])

def windows(k,E,t,lo,hi,elo,ehi,key,mode,F=None,lam=None):
    starts={w:np.unique(np.round(np.r_[np.arange(0,END-w+1e-12,STRIDE),END-w],10)) for w in WIDTHS}
    levels=np.unique(np.round(np.r_[STAGES,*[np.r_[s,s+w] for w,s in starts.items()]],10))
    L=landmarks(k,E,t,lo,hi,elo,ehi,levels,mode=='exact')
    def duration(a,b):
        i,j=np.searchsorted(levels,np.round([a,b],10)); l0=L['left'][i];r0=L['right'][i];l1=L['left'][j];r1=L['right'][j]
        # Bounds from disjoint blocks, not difference of independent uncertain cumulative times.
        return dict(step_est=L['k_est'][j]-L['k_est'][i],step_lo=max(0,int(k[l1]-k[r0])),step_hi=int(k[r1]-k[l0]),T_est=L['T_est'][j]-L['T_est'][i],T_lo=max(0.,lo[l1]-lo[r0]),T_hi=max(0.,hi[r1]-hi[l0]))
    access=duration(0,END); total=duration(0,1); allw=[]; peaks=[]; stages=[]
    common=dict(Winding=key[0],Numberline_Q=key[1],mode=mode)
    for a,b in zip(STAGES[:-1],STAGES[1:]):stages.append(dict(**common,p_start=a,p_end=b,**duration(a,b)))
    for w,ss in starts.items():
        ww=[]
        for a in ss:
            b=round(a+w,10);d=duration(a,b)
            row=dict(**common,width=w,p_start=a,p_end=b,p_center=(a+b)/2,**d,step_share_access=d['step_est']/access['step_est'],T_share_access=d['T_est']/access['T_est'])
            ww.append(row)
        allw+=ww
        for metric in ('step','T'):
            best=max(ww,key=lambda d:d[metric+'_est']);a=best['p_start'];b=best['p_end']; v=best[metric+'_est']; tol=1e-10*max(v,1)
            ties=[r for r in ww if abs(r[metric+'_est']-v)<=tol]; possible=[r for r in ww if r[metric+'_hi']>=best[metric+'_lo']]
            # Nonoverlapping alternatives: overlapping sliding windows are not independent contenders.
            alternatives=[r for r in ww if r['p_end']<=a+1e-10 or r['p_start']>=b-1e-10]
            resolved=bool(alternatives and best[metric+'_lo']>max(r[metric+'_hi'] for r in alternatives))
            row=dict(**best,criterion=metric,tie_count=len(ties),possible_center_min=min(r['p_center'] for r in possible),possible_center_max=max(r['p_center'] for r in possible),dominates_disjoint_bounds=resolved,share_total=v/total[metric+'_est'])
            for label,x,y in [('before',a-w,a),('after',b,b+w)]:
                # Adjacent equal-width windows may extend to termination only when inside access domain.
                if x>=-1e-10 and y<=END+1e-10:
                    # Levels may lack off-grid neighbors for END-aligned window; compute separately.
                    K=landmarks(k,E,t,lo,hi,elo,ehi,[max(0,x),min(END,y)],mode=='exact'); l0,l1=K['left'];r0,r1=K['right']; d=K['k_est'] if metric=='step' else K['T_est'];nv=d[1]-d[0]
                    nlo=max(0,(k[l1]-k[r0]) if metric=='step' else (lo[l1]-lo[r0]));nhi=max(0,(k[r1]-k[l0]) if metric=='step' else (hi[r1]-hi[l0]));row[label+'_speed_ratio']=v/nv if nv>0 else np.nan;row[label+'_speed_ratio_lo']=best[metric+'_lo']/nhi if nhi>0 else np.nan;row[label+'_speed_ratio_hi']=best[metric+'_hi']/nlo if nlo>0 else np.nan
                else:
                    for suffix in ('','_lo','_hi'):row[label+'_speed_ratio'+suffix]=np.nan
            # Observational association only: the historical F and lambda refer to the pre-update state.
            prog=np.maximum.accumulate((E[0]-E)/(E[0]-E[-1])); sample_mask=(prog>=a)&(prog<=b)
            row['sample_count_inside']=int(sample_mask.sum())
            row['energy_drop_window']=(b-a)*(E[0]-E[-1])
            for name,arr in [('force',F),('lambda',lam)]:
                values=np.asarray(arr)[sample_mask] if arr is not None else np.array([]); values=values[np.isfinite(values)]
                row[name+'_median']=float(np.median(values)) if len(values) else np.nan
                row[name+'_min']=float(np.min(values)) if len(values) else np.nan
                row[name+'_max']=float(np.max(values)) if len(values) else np.nan
            peaks.append(row)
    return allw,peaks,stages

def coarse(parent_cases,energy):
    out=[]
    for (w,q),g in energy.groupby(['Winding','Numberline_Q']):
        c=parent_cases.loc[(w,q)];g=g.sort_values('fraction');assert np.allclose(g.fraction,STAGES[1:-1]);N=int(c.last_observed_step)
        kl=np.r_[0,g.step_lower,N];kh=np.r_[0,g.step_upper,N];te=np.r_[0,g.T_access_est,c.T_observed_est];tl=np.r_[0,g.T_access_lo,c.T_observed_lo];th=np.r_[0,g.T_access_hi,c.T_observed_hi]
        for i,(a,b) in enumerate(zip(STAGES[:-1],STAGES[1:])):
            out.append(dict(Winding=w,Numberline_Q=q,p_start=a,p_end=b,step_lo=max(0,kl[i+1]-kh[i]),step_hi=kh[i+1]-kl[i],step_share_lo=max(0,kl[i+1]-kh[i])/N,step_share_hi=(kh[i+1]-kl[i])/N,T_est=te[i+1]-te[i],T_lo=max(0,tl[i+1]-th[i]),T_hi=max(0,th[i+1]-tl[i]),T_share_est=(te[i+1]-te[i])/te[-1]))
    return pd.DataFrame(out)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--nfs-root',type=Path,default=Path('/nfs-mount'));ap.add_argument('--preflight',action='store_true');args=ap.parse_args();out=args.out_dir;out.mkdir(parents=True,exist_ok=True)
    n=v44.authenticate(P,expected=PARENT);v44.authenticate(S/'inputs/reference_v43a',expected='08da6d7b9bcf2eae1a9ecb7acb3d4f5ea3e9d35d5e3f9f0fad3631f1a1d38241')
    cases=pd.read_csv(P/'historical_cases.csv');assert not cases.duplicated(['Winding','Numberline_Q']).any();cases=cases.set_index(['Winding','Numberline_Q']);targets=pd.read_csv(P/'population_feature_targets.csv');energy=pd.read_csv(P/'energy_crossings.csv');report=json.loads((P/'run_report.json').read_text());factor=report['calibration_scale'];fp=v44.gaussian_fingerprint();co=coarse(cases,energy);co.to_csv(out/'parent_stage_bounds.csv',index=False)
    keys=[tuple(x) for x in targets[['Winding','Numberline_Q']].to_numpy()]+[(4,216),(4,1269)]
    embedded={ (v44.infer_w(q,r[0]['E'],fp),q):p for p in (S/'inputs/historical_logs').glob('*.log') for q,r,_,_ in [v44.parse(p)] }
    if args.preflight:keys=list(embedded)
    results=[];peaks=[];stages=[];inventory=[];audit=[];missing=[]
    # Retain exact printed tokens for reproducibility, independent of server filesystem.
    with gzip.open(out/'historical_samples.csv.gz','wt',newline='') as f, gzip.open(out/'window_residence.csv.gz','wt',newline='') as wf:
        sw=csv.DictWriter(f,fieldnames=['Winding','Numberline_Q','k','E','Q','dt','F','lam','relE']);sw.writeheader();wwriter=None
        for i,key in enumerate(keys):
            w,q=key;c=cases.loc[key];p=embedded.get(key,args.nfs_root/f'winding_{w}_bi'/f'esecuzione_{q}.log')
            if not p.is_file():missing.append(dict(Winding=w,Numberline_Q=q,reason='missing log',path=str(p)));continue
            digest=v44.sha(p)
            if digest!=c.log_id:missing.append(dict(Winding=w,Numberline_Q=q,reason='SHA differs from v44',path=str(p)));continue
            qi,rows,status,term=v44.parse(p);wi=v44.infer_w(qi,rows[0]['E'],fp)
            if (wi,qi)!=key or status!=c.log_status:raise ValueError(f'identity mismatch {key}')
            for r in rows:sw.writerow(dict(Winding=w,Numberline_Q=q,**r))
            inventory.append(dict(Winding=w,Numberline_Q=q,sha256=digest,path=str(p),status=status,archive_match=c.archive_match,samples=len(rows),last_step=rows[-1]['k'],source_max_steps_exceeded=c.source_max_steps_exceeded))
            if status!='Converged' or c.archive_match!='MATCH_PRINTED':continue
            # Match parent clock exactly (holdout on W4).
            scale=report['calibration_scales'][f'4:{1269 if q==216 else 216}'] if key in v44.REF_KEYS else factor
            cc=v44.clock(rows);k=cc['k'];E=np.array([float(r['E']) for r in rows]);elo,ehi=np.array([v44.interval(r['E']) for r in rows]).T;t=v44.cum(np.clip(cc['trap']*scale,cc['block_lo'],cc['block_hi']));lo=v44.cum(cc['block_lo']);hi=v44.cum(cc['block_hi'])
            assert np.isclose(t[-1],c.T_observed_est,rtol=1e-10)
            ww,pp,ss=windows(k,E,t,lo,hi,elo,ehi,key,'historical',np.array([float(r['F']) if r['F'] is not None else np.nan for r in rows]),np.array([float(r['lam']) if r['lam'] is not None else np.nan for r in rows]));peaks+=pp;stages+=ss
            if key in v44.REF_KEYS:
                df,meta=v44.read_reference(key,S/'inputs/reference_v43a');assert v44.compare_samples(rows,df,meta,50,1.2,.005);ke=np.arange(len(df));ee=df.energy.to_numpy();tt=df['T'].to_numpy();wx,px,sx=windows(ke,ee,tt,tt,tt,ee,ee,key,'exact',df.force_norm.to_numpy());ww+=wx;peaks+=px;stages+=sx
                for h,x in zip(pp,px):audit.append(dict(Winding=w,Numberline_Q=q,width=h['width'],criterion=h['criterion'],historical_center=h['p_center'],exact_center=x['p_center'],center_error=h['p_center']-x['p_center'],historical_share=h['share_total'],exact_share=x['share_total'],exact_center_in_possible=h['possible_center_min']-1e-10<=x['p_center']<=h['possible_center_max']+1e-10))
            if wwriter is None:wwriter=csv.DictWriter(wf,fieldnames=list(ww[0]));wwriter.writeheader()
            wwriter.writerows(ww)
            if i%50==0:print(f'processed {i+1}/{len(keys)}: W{w} Q{q}',flush=True)
    # Distinct output schemas, with no silent extrapolation through missing or stiffness points.
    pd.DataFrame(inventory).to_csv(out/'log_inventory.csv',index=False);pd.DataFrame(missing,columns=['Winding','Numberline_Q','reason','path']).to_csv(out/'missing_logs.csv',index=False)
    pk=pd.DataFrame(peaks);
    if pk.empty:raise SystemExit('No authenticated convergent trajectories')
    pk.to_csv(out/'dominant_windows.csv',index=False);pd.DataFrame(stages).to_csv(out/'stage_residence.csv',index=False);pd.DataFrame(audit).to_csv(out/'reference_localization.csv',index=False)
    adj=[];cross=[]
    for (w,mode,width,crit),g in pk.groupby(['Winding','mode','width','criterion']):
        g=g.sort_values('Numberline_Q');rr=list(g.to_dict('records'))
        for a,b in zip(rr,rr[1:]):
            if b['Numberline_Q']!=a['Numberline_Q']+1:continue
            adj.append(dict(Winding=w,mode=mode,width=width,criterion=crit,Q_left=a['Numberline_Q'],Q_right=b['Numberline_Q'],delta_center=b['p_center']-a['p_center'],delta_share_total=b['share_total']-a['share_total'],possible_center_disjoint=bool(a['possible_center_max']<b['possible_center_min'] or b['possible_center_max']<a['possible_center_min'])))
    for (w,q,mode,crit),g in pk.groupby(['Winding','Numberline_Q','mode','criterion']):
        cross.append(dict(Winding=w,Numberline_Q=q,mode=mode,criterion=crit,center_span=g.p_center.max()-g.p_center.min(),common_window_intersection=max(0,g.p_end.min()-g.p_start.max()),all_disjoint_dominance=bool(g.dominates_disjoint_bounds.all())))
    pd.DataFrame(adj,columns=['Winding','mode','width','criterion','Q_left','Q_right','delta_center','delta_share_total','possible_center_disjoint']).to_csv(out/'adjacent_localization.csv',index=False);pd.DataFrame(cross).to_csv(out/'scale_persistence.csv',index=False)
    summary=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',scope='preflight' if args.preflight else 'historical_logs_only',parent_manifest_sha256=PARENT,parent_verified_files=n,requested=len(keys),authenticated_logs=len(inventory),missing_or_changed=len(missing),converged_historical=int(len(pk[pk['mode']=='historical'])/6),exact_controls=len(audit)//6,parent_stage_rows=len(co),dominant_window_rows=len(pk),widths=WIDTHS,stride=STRIDE,access_endpoint=END,limitations=['Equal energy progress is not state-space distance.','Sampled residence estimates assume linear interpolation; step bounds use monotonic energy and printed precision.','Time bounds conditional on v44 adaptive rule; W4 calibration not validated for W1/W2.','Last stage ends at numerical termination, not first equality of printed energy.','Stiffness histories retained but excluded from equilibrium-normalized stages.','Slow numerical passage is not proof of metastability or physical gates.'])
    (out/'run_report.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'scientific_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
    if missing and not args.preflight:raise SystemExit('Incomplete authenticated log coverage; see missing_logs.csv')
if __name__=='__main__':main()
