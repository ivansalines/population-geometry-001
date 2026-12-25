#!/usr/bin/env python3
"""Static susceptibility and separate synthetic relaxation controls; no physical scar claim."""
import argparse, io, json, hashlib, math
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import pandas as pd
from auth_v36 import load
from parent_reference import authenticated,sha
from inspect_population_geometry_v29 import dot
from energy_reference_v27 import exact_case
from inspect_population_geometry_v34 import jet
from inspect_population_geometry_v35 import fields,area_field
from inspect_population_geometry_v36 import geometry_jet,white,spectral,classify,square_index,LABELS
from inspect_population_geometry_v37 import selftest as selftest37

def evaluate(ev,keys,ix,sc,r,t):
    good=np.all((ev['density'][ix]>0)&(ev['area_ratio'][ix]>0)&(ev['abs_holonomy'][ix]>0),axis=1)
    kk=[k for k,g in zip(keys,good) if g];ii=ix[good];sq,ids=square_index(kk)
    gj=geometry_jet(ev,ii,r,sc);a,H=white(*jet(area_field(ev,t),ii,r,*sc[:2]),gj);sp=spectral(a,H,gj)
    status,cm,gm,co,nc,_=classify(sp,ids,kk,ev,ii,sc)
    U,S=sp[2:];sg=np.where(np.einsum('nki,ni->nk',U[ids],U[ids[:,0]])>=0,1.,-1.);rr=S[ids]*sg
    clearance=np.maximum(rr.min(1),-rr.max(1))/np.maximum(np.max(abs(rr),axis=1),1e-300)
    return pd.DataFrame(dict(W=sq[:,0],Q=sq[:,1],status=status,clearance=clearance,concavity_margin=cm,eigengap_margin=gm,bracket=(rr.min(1)<0)&(rr.max(1)>0))).set_index(['W','Q'])

def pair_controls(recent,controls,max_q=150):
    """One-to-one greedy same-W controls, factor-two clearance gate; no history equivalence claim."""
    used=set();pairs=[]
    for key,row in recent.sort_index().iterrows():
        c=controls[controls.index.get_level_values('W')==key[0]]
        q=c.index.get_level_values('Q').to_numpy(); cl=c.clearance.to_numpy(); ratio=np.abs(np.log(np.maximum(cl,1e-300)/max(row.clearance,1e-300)))
        ok=(abs(q-key[1])<=max_q)&(ratio<=np.log(2))&np.array([k not in used for k in c.index],dtype=bool)
        cand=np.flatnonzero(ok)
        if len(cand):
            i=cand[np.argmin(ratio[cand]+abs(q[cand]-key[1])/max_q)];other=c.index[i];used.add(other)
        else:other=None
        pairs.append((key,other))
    return pairs

def first_hit(a,hit):
    ii=np.flatnonzero(hit);return float(a[ii[0]]) if len(ii) else None

def synthetic():
    # Positive and negative controls only, no fitted population dynamics.
    rows=[];overlap=[]
    for tau_a,tau_m,m0,label in [(1.,4.,.6,'slow_memory'),(1.,1.,.6,'equal_times'),(1.,.25,.6,'fast_memory'),(1.,4.,0.,'no_memory')]:
        for delay in [0,.025,.05,.1,.25,.5,1,2,3,4,6,8,12,16,24]:
            A=.8*np.exp(-delay/tau_a);M=m0*np.exp(-delay/tau_m)
            # Instantaneous challenge P with opening A+(1+M)P >= 1.
            virgin=1.;opening_only=1-A;conditioned=(1-A)/(1+M)
            rows.append(dict(model=label,tau_aperture=tau_a,tau_memory=tau_m,delay=delay,aperture=A,memory=M,virgin_threshold=virgin,aperture_matched_threshold=opening_only,conditioned_threshold=conditioned,apparent_reduction=1-conditioned,opening_matched_reduction=1-conditioned/opening_only,geometrically_closed=A<=.01))
    # normalized L2 overlap of delayed causal exponential response kernels (analytic).
    for ratio in [.25,.5,1,2,4]:
        for delay in [0,.025,.05,.1,.25,.5,1,2,4,8]:
            # opening at s=0, relaxation kernel at s=delay, times normalized to tau_a=1
            c=2*np.sqrt(ratio)/(1+ratio)*np.exp(-delay)
            overlap.append(dict(tau_ratio=ratio,delay_over_tau_a=delay,cosine_overlap=float(c),distinction=float(np.sqrt(max(0,1-c*c)))))
    return rows,overlap

def selftest():
    selftest37(); a,b=synthetic();d=pd.DataFrame(a);assert np.allclose(d[d.model=='no_memory'].opening_matched_reduction,0)
    assert d[(d.model=='slow_memory')&d.geometrically_closed].opening_matched_reduction.max()>0.05
    assert np.isclose(pd.DataFrame(b).query('tau_ratio==1 and delay_over_tau_a==0').cosine_overlap.iloc[0],1)
    assert first_hit([1,2,3],[False,True,False])==2 and first_hit([1,2],[False,False]) is None
    a=pd.DataFrame({'W':[1,1],'Q':[1,2],'clearance':[.1,.1]}).set_index(['W','Q']);b=pd.DataFrame({'W':[1],'Q':[3],'clearance':[.11]}).set_index(['W','Q']);assert sum(v is not None for _,v in pair_controls(a,b))==1
    print('V38 SELF TEST PASS: matched-control uniqueness, censored sampled threshold, synthetic relaxation and overlap controls',flush=True)

def main():
    p=argparse.ArgumentParser()
    for i in (1,*range(28,38)):p.add_argument('--parent-v'+str(i),default='population_geometry_v'+str(i))
    p.add_argument('--out-dir',default='population_geometry_v38');p.add_argument('--self-test',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    ctx=load(a);E,U,C,roots,cases,geos,scales,st,man,counts,raw,parentdata=[ctx[k] for k in ('E','U','C','roots','cases','geos','scales','st','man','counts','raw','parentdata')]
    for k,anchor,keep in [(36,'square_transitions.csv',['run_report.json']),(37,'front_summary.csv',['run_report.json','front_summary.csv','square_events.csv','reverse_controls.csv'])]:
        data,hh,m=authenticated(getattr(a,'parent_v'+str(k)),anchor,keep);rep=json.loads(data['run_report.json']);assert all(rep['parent_manifests'][str(i)]==man[i] for i in man) and rep['source_points_sha256']==sha(raw);man[k]=m;counts[k]=len(hh)
    assert rep['scope']=='full'; events=pd.read_csv(io.BytesIO(data['square_events.csv']));events=events[events.witness.isna()];front=pd.read_csv(io.BytesIO(data['front_summary.csv']));front=front[front.witness.isna()];rev=pd.read_csv(io.BytesIO(data['reverse_controls.csv']));assert not rev.status_changes.any() and not rev.max_gauge_aligned_S_difference.any()
    print('AUTHENTICATED',counts,'points',len(E),flush=True)
    wt=pd.read_csv(io.BytesIO(parentdata[33]['exact_witnesses.csv']),dtype={'direction_exact':str});witnesses={name:{(int(t.W),int(t.Q)):F(t.direction_exact) for t in gg.itertuples()} for name,gg in wt.groupby('witness') if name.endswith(('_strong','_weak')) or name in ('left_support','right_support')}
    if a.smoke:witnesses={k:v for k,v in witnesses.items() if k.endswith('_strong')}
    amps=[F(1,10**8),F(1,10**6)] if a.smoke else [F(1,10**8),F(3,10**8),F(1,10**7),F(3,10**7),F(1,10**6)]
    times=[.65,.675,.7] if a.smoke else [.6,.625,.65,.675,.7,.725,.75,.875,1.]
    configs=[(1,1,1)] if a.smoke else [(alpha,h,r) for alpha in (1.,1.375,2.) for h in (1,2) for r in (1,2)]
    rr=[];br=[];pairsout=[];thresholds=[];summary=[];checks=[];returnctrl=[];wvec={}
    for name,x in witnesses.items():
        assert set(x)==set(U) and all(dot(t,x)==0 for t in C);vec=np.array([float(x[k]) for k in U]);wvec[name]=vec
        for amp in amps:
            for sign in (-1,1):
                ep={**E,**{k:E[k]+sign*amp*x[k] for k in U}}
                for key,(cell,_) in cases.items():
                    old=roots[key];new=exact_case(*key,cell,ep,'raw');sh=[new['root']-old['root']]+[u-v for u,v in zip(new['pair'],old['pair'])]+[u-v for u,v in zip(new['projected'],old['projected'])];assert not any(sh) and new['beta']==old['beta'];rr.append(dict(witness=name,amplitude=float(amp),sign=sign,W_lo=key[0],W_hi=key[1],q_stride=key[2],method=key[3],all_nine_roots_exact=True,beta_change_exact=0))
    for alpha,h,r in configs:
        sc=(scales[0],scales[1],scales[2]/alpha);g=geos[h];keys,ix=st[h,r];ev=fields(g,sc);tag=dict(alpha=alpha,h=h,r=r)
        pe=events[(events.alpha==alpha)&(events.h==h)&(events.r==r)].sort_values('t_to');pf=front[(front.alpha==alpha)&(front.h==h)&(front.r==r)]
        init=evaluate(ev,keys,ix,sc,r,0);ever=set(init[init.status==0].index);last={};target={};prev=0.
        for t in times:
            for row in pe[(pe.t_to>prev+1e-10)&(pe.t_to<=t+1e-10)].itertuples():
                k=(row.W,row.Q)
                if row.to_status=='ridge':ever.add(k);last.pop(k,None)
                if row.from_status=='ridge':last[k]=float(row.t_to)
            prev=t;now=evaluate(ev,keys,ix,sc,r,t);expected=pf[np.isclose(pf.t,t,atol=1e-10,rtol=0)];assert len(expected)==1 and int(expected.ridge.iloc[0])==int((now.status==0).sum());checks.append(dict(**tag,t=t,parent_ridges=int(expected.ridge.iloc[0]),recomputed_ridges=int((now.status==0).sum())))
            recent=now.loc[[k for k,lt in last.items() if k in now.index and 0<=t-lt+1e-10<=.0500000002]];recent=recent[recent.status==6];controls=now[(now.status==6)&~now.index.isin(ever)]
            pairs=pair_controls(recent,controls);selected={}
            for num,(k,c) in enumerate(pairs):
                z=recent.loc[k];pairid=num;selected[(k,'recent')]=(pairid,z,float(last[k]));
                if c is not None:selected[(c,'control')]=(pairid,controls.loc[c],None)
                pairsout.append(dict(**tag,t=t,pair=pairid,W=k[0],Q=k[1],loss_t=last[k],age=t-last[k],clearance=float(z.clearance),control_W=c[0] if c else None,control_Q=c[1] if c else None,control_clearance=float(controls.loc[c].clearance) if c else None,matched=c is not None))
            target[t]=(now,selected)
        for name,vec in wvec.items():
            for sign in (-1,1):
                collected={t:[] for t in times}
                for amp in amps:
                    ep=fields(g,sc,vec,sign*float(amp));bn=np.unique(g['bd'][:,1:]);nd=float(np.max(abs(ep['node_normal'][bn]-ev['node_normal'][bn])));assert h!=1 or nd<1e-14;br.append(dict(**tag,witness=name,amplitude=float(amp),sign=sign,boundary_normal_max=nd))
                    for t in times:
                        if not target[t][1]:continue
                        cur=evaluate(ep,keys,ix,sc,r,t);collected[t].append(cur)
                for t in times:
                    now,sel=target[t]
                    if not sel:continue
                    for (k,role),(pair,z,lt) in sel.items():
                        status=[int(c.loc[k].status) if k in c.index else -1 for c in collected[t]];bk=[bool(c.loc[k].bracket) if k in c.index else False for c in collected[t]];hit=[x==0 for x in status];valid=[x>=0 for x in status]
                        thresholds.append(dict(**tag,t=t,pair=pair,role=role,W=k[0],Q=k[1],loss_t=lt,age=t-lt if lt is not None else None,clearance=float(z.clearance),concavity_margin=float(z.concavity_margin),eigengap_margin=float(z.eigengap_margin),witness=name,sign=sign,status_sequence=';'.join(map(str,status)),bracket_sequence=''.join('1' if v else '0' for v in bk),first_ridge_amplitude=first_hit(amps,hit),first_bracket_amplitude=first_hit(amps,bk),all_samples_valid=all(valid),ridge_detected=any(hit),bracket_detected=any(bk),ridge_nonmonotone=any(hit[i] and not hit[i+1] for i in range(len(hit)-1))))
            # Static release control: re-evaluation at exactly original state after all challenges.
            for t in times:
                before=target[t][0];after=evaluate(ev,keys,ix,sc,r,t);assert before.equals(after);returnctrl.append(dict(**tag,t=t,witness=name,status_changes=int((before.status!=after.status).sum()),max_clearance_difference=float(abs(before.clearance-after.clearance).max())))
        print('AUDIT',tag,'targets',sum(len(v[1]) for v in target.values()),flush=True)
    df=pd.DataFrame(thresholds)
    if len(df):
        for key,gg in df.groupby(['alpha','h','r','t','witness','sign']):
            valid=gg[gg.all_samples_valid];pv=valid.pivot(index='pair',columns='role',values=['ridge_detected','bracket_detected','first_ridge_amplitude']);pv=pv.dropna(subset=[('ridge_detected','recent'),('ridge_detected','control')]) if 'control' in valid.role.values and 'recent' in valid.role.values else pd.DataFrame()
            row=dict(zip(['alpha','h','r','t','witness','sign'],[v.item() if isinstance(v,np.generic) else v for v in key]));n=len(pv);row.update(recent_total=int((gg.role=='recent').sum()),recent_valid_total=int((valid.role=='recent').sum()),recent_all_valid_ridge_hits=int(valid.loc[valid.role=='recent','ridge_detected'].sum()),recent_all_valid_bracket_hits=int(valid.loc[valid.role=='recent','bracket_detected'].sum()),valid_matched_pairs=n,recent_ridge_hits=int(pv[('ridge_detected','recent')].sum()) if n else 0,control_ridge_hits=int(pv[('ridge_detected','control')].sum()) if n else 0,recent_only_hits=int((pv[('ridge_detected','recent')].astype(bool)&~pv[('ridge_detected','control')].astype(bool)).sum()) if n else 0,control_only_hits=int((~pv[('ridge_detected','recent')].astype(bool)&pv[('ridge_detected','control')].astype(bool)).sum()) if n else 0,recent_bracket_hits=int(pv[('bracket_detected','recent')].sum()) if n else 0,control_bracket_hits=int(pv[('bracket_detected','control')].sum()) if n else 0);summary.append(row)
    synth,overlap=synthetic();records=dict(matched_cells=pairsout,challenge_thresholds=thresholds,challenge_summary=summary,static_return_controls=returnctrl,parent_count_checks=checks,root_replay=rr,boundary_replay=br,synthetic_relaxation=synth,synthetic_kernel_overlap=overlap)
    for k,rows in records.items():
        if rows:pd.DataFrame(rows).to_csv(out/(k+'.csv'),index=False)
    limits=['Population calculations are static; t is not time. Recent means a prior sampled ridge loss along a prescribed homotopy. Never means not observed as ridge at sampled t up to the test. Neither is material history.','At fixed alpha and t energy perturbations alter the induced graph metric; no fixed-geometry or kinetic interpretation.','First hit is a sampled amplitude, not a continuous critical threshold. No hit is censored at the largest tested amplitude, not infinite resistance. Invalid support is distinct from no hit.','Matching uses W, Q proximity and current clearance; residual confounding including perturbation support and spectral posture remains. No scar inference.','Synthetic two-exponential responses and challenge law are assumed controls, not fitted population or Q550 dynamics. No physical relaxation time inferred.','Root and original h1 boundary constraints are algebraic; no solver admissibility.']
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',scope='smoke' if a.smoke else 'full',source_points_sha256=sha(raw),parent_manifests=man,parent_hashes_verified=counts,points=len(E),locked_exact_nullity=116,configs=configs,weights=times,amplitudes=[float(x) for x in amps],witnesses=list(wvec),rows={k:len(v) for k,v in records.items()},limitations=limits)
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'scientific_summary.json').write_text(json.dumps(dict(**report,challenge_summary=summary,source_tables=[k+'.csv' for k,v in records.items() if v]),indent=2)+'\n');lines=['# Population Geometry v38 — Scientific report',f"Scope: {report['scope']}; classification: {report['classification']}",'','## Sampled challenge counts',f"Matched-cell rows: {len(pairsout)}; with control: {sum(z['matched'] for z in pairsout)}.",f"Challenge rows: {len(thresholds)}; ridge detections: {sum(z['ridge_detected'] for z in thresholds)}; bracket detections: {sum(z['bracket_detected'] for z in thresholds)}.",f"Exact root replays: {len(rr)}. Static return checks: {len(returnctrl)} (all identical).",'Zero valid matched pairs means that a preferential susceptibility comparison is unavailable, not that no reopening occurred. Unpaired hit counts are separately retained in challenge_summary.csv.','','## Paired challenge summaries','| Alpha | h/r | t | Witness | Sign | Pairs | Recent hits | Control hits |','|---|---|---|---|---|---:|---:|---:|']+['| {alpha} | {h}/{r} | {t} | {witness} | {sign} | {valid_matched_pairs} | {recent_ridge_hits} | {control_ridge_hits} |'.format(**z) for z in summary]+['','## Limitations']+['- '+v for v in limits];(out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(lines)+'\n');(out/'csv_dictionary.json').write_bytes((Path(__file__).resolve().parent.parent/'csv_dictionary.json').read_bytes());(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
