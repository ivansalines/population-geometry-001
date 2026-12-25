#!/usr/bin/env python3
"""Localized static rechallenge with nested sampled response windows and gated controls."""
import argparse, io, json, math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import pandas as pd
from auth_v36 import load
from parent_reference import authenticated, sha
from inspect_population_geometry_v29 import dot, echelon
from energy_reference_v27 import exact_case
from inspect_population_geometry_v35 import fields
from inspect_population_geometry_v36 import square_index
from inspect_population_geometry_v38 import evaluate, selftest as selftest38
from summarize_v39_windows import augment

ANCHORS=[F(1,10**8),F(3,10**8),F(1,10**7),F(3,10**7),F(1,10**6)]
PILOT=F(1,10**9)

def grid():
    coarse=[F(0),F(1,10**9),F(3,10**9),*ANCHORS]
    return sorted(set(coarse+[a+(b-a)*F(i,4) for a,b in zip(coarse[3:],coarse[4:]) for i in (1,2,3)]))

def runs(hit,valid):
    """Maximal sampled positive runs; invalid neighbors never imply a negative bracket."""
    out=[]; i=0
    while i<len(hit):
        if not (valid[i] and hit[i]):i+=1;continue
        j=i
        while j+1<len(hit) and valid[j+1] and hit[j+1]:j+=1
        out.append((i,j,'bounded' if i>0 and valid[i-1] else ('left_censored' if i==0 else 'invalid_neighbor'), 'bounded' if j+1<len(hit) and valid[j+1] else ('right_censored' if j+1==len(hit) else 'invalid_neighbor')));i=j+1
    return out

def structural_support(g,keys,ix,vec):
    # Conservative dependency mask: nonzero energy source OR nonzero coefficient in a slope stencil.
    nz=vec!=0; node=np.any(g['energy_direction'][:,nz]!=0,axis=1)
    node[g['active']]|=np.any(g['J'][:,:,nz]!=0,axis=(1,2))
    cell=np.any(node[g['ci']],axis=1); deriv=np.any(cell[ix],axis=1);sq,ids=square_index(keys)
    return set(map(tuple,sq[np.any(deriv[ids],axis=1)]))

def matches(recent,controls,max_dw):
    """Deterministic one-to-one greedy, within the prespecified local support.
    No outcomes above the pilot are used. Independent same-W and adjacent-W analyses.
    """
    used=set(); result=[]
    for key,z in recent.sort_index().iterrows():
        c=controls; w=c.index.get_level_values('W').to_numpy();q=c.index.get_level_values('Q').to_numpy()
        dq=abs(q-key[1]);dw=abs(w-key[0]);
        ratios=[]
        for name,floor in [('clearance',1e-12),('concavity_margin',1e-12),('eigengap_margin',1e-12),('pilot_abs',1e-8)]:
            ratios.append(np.abs(np.log(np.maximum(c[name].to_numpy(),floor)/max(float(z[name]),floor))))
        ok=(dw<=max_dw)&(dq<=20)&(ratios[0]<=np.log(2))&(ratios[1]<=np.log(2))&(ratios[2]<=np.log(2))&(ratios[3]<=np.log(3))&(c.pilot_sign.to_numpy()==z.pilot_sign)&np.array([k not in used for k in c.index],bool)
        ii=np.flatnonzero(ok)
        if len(ii):
            score=sum(ratios)+dq/20+dw; j=ii[np.argmin(score[ii])]; k=c.index[j];used.add(k);result.append((key,k,float(score[j])))
        else:result.append((key,None,None))
    return result

def pilot_frame(base,p,m):
    b=base.copy(); b['pilot_delta']=p.clearance.reindex(b.index)-b.clearance
    b['pilot_opposite_delta']=m.clearance.reindex(b.index)-b.clearance
    # Use sign-specific finite response, not an asserted infinitesimal derivative.
    b['pilot_abs']=abs(b.pilot_delta); b['pilot_sign']=np.where(b.pilot_abs<=1e-8,0,np.sign(b.pilot_delta))
    return b[b.pilot_delta.notna()&b.pilot_opposite_delta.notna()&(b.status==6)&(p.status.reindex(b.index)==6)&(m.status.reindex(b.index)==6)]

def selftest():
    selftest38(); assert len(grid())==20 and all(x in grid() for x in ANCHORS)
    assert runs([False,True,False,True,True],[True]*5)==[(1,1,'bounded','bounded'),(3,4,'bounded','right_censored')]
    assert runs([False,True,False],[False,True,False])==[(1,1,'invalid_neighbor','invalid_neighbor')]
    d=pd.DataFrame(dict(W=[1,1,2],Q=[10,11,10],clearance=[.1]*3,concavity_margin=[.2]*3,eigengap_margin=[.3]*3,pilot_abs=[.01]*3,pilot_sign=[-1]*3)).set_index(['W','Q']);assert matches(d.iloc[:1],d.iloc[1:],0)[0][1]==(1,11)
    c=d.iloc[1:].copy();c['pilot_sign']=1;assert matches(d.iloc[:1],c,1)[0][1] is None
    print('V39 SELF TEST PASS: nested amplitudes, disjoint windows, invalid censoring, oriented local matching',flush=True)

def main():
    p=argparse.ArgumentParser()
    for i in (1,*range(28,39)):p.add_argument('--parent-v'+str(i),default='population_geometry_v'+str(i))
    p.add_argument('--out-dir',default='population_geometry_v39');p.add_argument('--smoke',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    ctx=load(a);E,U,C,roots,cases,geos,scales,st,man,counts,raw,parentdata=[ctx[k] for k in ('E','U','C','roots','cases','geos','scales','st','man','counts','raw','parentdata')]
    for k,anchor,keep in [(36,'square_transitions.csv',['run_report.json']),(37,'front_summary.csv',['run_report.json','square_events.csv','front_summary.csv']),(38,'matched_cells.csv',['run_report.json','matched_cells.csv','challenge_thresholds.csv'])]:
        data,hh,m=authenticated(getattr(a,'parent_v'+str(k)),anchor,keep);rep=json.loads(data['run_report.json']);assert all(rep['parent_manifests'][str(i)]==man[i] for i in man) and rep['source_points_sha256']==sha(raw) and rep['scope']=='full';man[k]=m;counts[k]=len(hh);parentdata[k]=data
    print('AUTHENTICATED',counts,'points',len(E),'locked nullity',len(U)-len(echelon(C)),flush=True)
    ev37=pd.read_csv(io.BytesIO(parentdata[37]['square_events.csv']));ev37=ev37[ev37.witness.isna()]
    front=pd.read_csv(io.BytesIO(parentdata[37]['front_summary.csv']));front=front[front.witness.isna()]
    rec38=pd.read_csv(io.BytesIO(data['matched_cells.csv'])); ch38=pd.read_csv(io.BytesIO(data['challenge_thresholds.csv']));ch38=ch38[ch38.role=='recent'].set_index(['alpha','h','r','t','W','Q','witness','sign']);assert ch38.index.is_unique
    wt=pd.read_csv(io.BytesIO(parentdata[33]['exact_witnesses.csv']),dtype={'direction_exact':str});witnesses={name:{(int(t.W),int(t.Q)):F(t.direction_exact) for t in gg.itertuples()} for name,gg in wt.groupby('witness') if name.endswith(('_strong','_weak')) or name in ('left_support','right_support')}
    if a.smoke:witnesses={k:v for k,v in witnesses.items() if k.endswith('_strong')}
    amps=grid(); times=[.65,.675,.7] if a.smoke else [.6,.625,.65,.675,.7,.725,.75,.875,1.]
    configs=[(1.,1,1)] if a.smoke else [(alpha,h,r) for alpha in (1.,1.375,2.) for h in (1,2) for r in (1,2)]
    records={k:[] for k in ['support_coverage','matched_controls','response_sequences','response_windows','paired_summary','anchor_checks','root_replay','boundary_replay','static_return_controls','parent_count_checks']}
    vecs={}; anchor_idx=[amps.index(x) for x in ANCHORS]; mid_idx=sorted(set(anchor_idx+[amps.index((x+y)/2) for x,y in zip(ANCHORS,ANCHORS[1:])]))
    # Exact nullspace condition covers every amplitude; independently replay pilot and every positive sample.
    for name,x in witnesses.items():
        assert set(x)==set(U) and all(dot(t,x)==0 for t in C);vecs[name]=np.array([float(x[k]) for k in U]);
        for amp in amps[1:]:
            for sign in (-1,1):
                ep={**E,**{k:E[k]+sign*amp*x[k] for k in U}}
                for key,(cell,_) in cases.items():
                    old=roots[key];new=exact_case(*key,cell,ep,'raw');sh=[new['root']-old['root']]+[u-v for u,v in zip(new['pair'],old['pair'])]+[u-v for u,v in zip(new['projected'],old['projected'])];assert not any(sh) and new['beta']==old['beta'];records['root_replay'].append(dict(witness=name,amplitude=float(amp),sign=sign,W_lo=key[0],W_hi=key[1],q_stride=key[2],method=key[3],all_nine_roots_exact=True,beta_change_exact=0))
    for alpha,h,r in configs:
        sc=(scales[0],scales[1],scales[2]/alpha);g=geos[h];keys,ix=st[h,r];ev=fields(g,sc);tag=dict(alpha=alpha,h=h,r=r)
        pe=ev37[(ev37.alpha==alpha)&(ev37.h==h)&(ev37.r==r)].sort_values('t_to');pf=front[(front.alpha==alpha)&(front.h==h)&(front.r==r)]
        init=evaluate(ev,keys,ix,sc,r,0);ever=set(init[init.status==0].index);last={};base={};recent={};never={};oldloss={};prev=0.
        for t in times:
            for row in pe[(pe.t_to>prev+1e-10)&(pe.t_to<=t+1e-10)].itertuples():
                k=(row.W,row.Q)
                if row.to_status=='ridge':ever.add(k);last.pop(k,None)
                if row.from_status=='ridge':last[k]=float(row.t_to)
            prev=t;now=evaluate(ev,keys,ix,sc,r,t);base[t]=now;expected=pf[np.isclose(pf.t,t,atol=1e-10,rtol=0)];n=int((now.status==0).sum());assert len(expected)==1 and n==int(expected.ridge.iloc[0]);records['parent_count_checks'].append(dict(**tag,t=t,parent_ridges=n,recomputed_ridges=n))
            pr=rec38[(rec38.alpha==alpha)&(rec38.h==h)&(rec38.r==r)&np.isclose(rec38.t,t,rtol=0,atol=1e-10)];ks=set(zip(pr.W,pr.Q));rs={k for k,lt in last.items() if k in now.index and -1e-10<=t-lt<=.0500000002 and now.loc[k,'status']==6};assert ks==rs
            recent[t]=ks;never[t]=set(now[now.status==6].index)-ever;oldloss[t]={k for k,lt in last.items() if t-lt>=.15-1e-10 and k in now.index and now.loc[k,'status']==6}
        for name,vec in vecs.items():
            support=structural_support(g,keys,ix,vec)
            pp=fields(g,sc,vec,float(PILOT));pm=fields(g,sc,vec,-float(PILOT));pil={s:{t:evaluate(p,keys,ix,sc,r,t) for t in times} for s,p in [(1,pp),(-1,pm)]}
            for sign in (-1,1):
                label=dict(**tag,witness=name,sign=sign); selected={}; pairsets={};
                for t in times:
                    b=base[t]; eligible=pilot_frame(b,pil[sign][t],pil[-sign][t]); eligible=eligible[eligible.index.isin(support)]
                    rr=eligible[eligible.index.isin(recent[t])]; targets=set(b.index)&recent[t]&support; selected[t]=set(targets);pairsets[t]=[]
                    for role,pool in [('never',never[t]),('older_loss',oldloss[t])]:
                        cc=eligible[eligible.index.isin(pool)]
                        for maxdw in (0,1):
                            pairs=matches(rr,cc,maxdw);matched=[(k,c) for k,c,_ in pairs if c is not None];selected[t].update(c for _,c in matched);pairsets[t].extend((role,maxdw,k,c) for k,c in matched)
                            records['support_coverage'].append(dict(**label,t=t,control_class=role,max_delta_W=maxdw,recent_total=len(recent[t]),recent_in_support=len(targets),recent_pilot_eligible=len(rr),controls_in_support=len(set(b.index)&pool&support),controls_pilot_eligible=len(cc),matched=len(matched)))
                            for k,c,score in pairs:
                                if c is None:continue
                                z=rr.loc[k];v=cc.loc[c];records['matched_controls'].append(dict(**label,t=t,control_class=role,max_delta_W=maxdw,W=k[0],Q=k[1],control_W=c[0],control_Q=c[1],score=score,**{prefix+col:float(row[col]) for prefix,row in [('recent_',z),('control_',v)] for col in ['clearance','concavity_margin','eigengap_margin','pilot_delta','pilot_opposite_delta']}))
                # Restrict archival to selected squares; evaluate globally to preserve v36 spectral normalization.
                scans={t:[] for t in times}
                for amp in amps:
                    cur=ev if amp==0 else (pp if sign==1 else pm) if amp==PILOT else fields(g,sc,vec,sign*float(amp));bn=np.unique(g['bd'][:,1:]);nd=float(np.max(abs(cur['node_normal'][bn]-ev['node_normal'][bn])));assert h!=1 or nd<1e-14
                    records['boundary_replay'].append(dict(**label,amplitude=float(amp),boundary_normal_max=nd))
                    for t in times:
                        if not selected[t]:continue
                        e=base[t] if amp==0 else pil[sign][t] if amp==PILOT else evaluate(cur,keys,ix,sc,r,t); idx=sorted(selected[t]);v=e.reindex(pd.MultiIndex.from_tuples(idx,names=['W','Q']));scans[t].append((v.status.fillna(-1).to_numpy(int),v.bracket.fillna(False).to_numpy(bool)))
                for t in times:
                    if not selected[t]:continue
                    idx=sorted(selected[t]); status=np.array([v[0] for v in scans[t]]).T;bracket=np.array([v[1] for v in scans[t]]).T;hits={}
                    for k,seq,bk in zip(idx,status,bracket):
                        valid=seq>=0;hit=seq==0;wr=runs(hit,valid);coarse=runs(hit[anchor_idx],valid[anchor_idx]);mid=runs(hit[mid_idx],valid[mid_idx]);first=next((float(amps[i]) for i in range(len(amps)) if hit[i]),None);z=base[t].loc[k];hits[k]=(bool(hit.any()),bool(valid.all()),len(wr),first)
                        role='recent' if k in recent[t] else 'never' if k in never[t] else 'older_loss';records['response_sequences'].append(dict(**label,t=t,W=k[0],Q=k[1],role=role,clearance=float(z.clearance),concavity_margin=float(z.concavity_margin),eigengap_margin=float(z.eigengap_margin),status_sequence=';'.join(map(str,seq)),bracket_sequence=''.join('1' if x else '0' for x in bk),valid_all=bool(valid.all()),ridge_detected=bool(hit.any()),bracket_detected=bool((bk&valid).any()),first_ridge_amplitude=first,windows_parent=len(coarse),windows_mid=len(mid),windows_fine=len(wr),nonmonotone=bool(np.any(hit[:-1]&valid[1:]&~hit[1:]))))
                        if role=='recent':
                            old=ch38.loc[(alpha,h,r,t,k[0],k[1],name,sign)];ss=';'.join(map(str,seq[anchor_idx]));bb=''.join('1' if x else '0' for x in bk[anchor_idx]);assert ss==old.status_sequence and bb==str(old.bracket_sequence).zfill(5),(label,t,k,ss,old.status_sequence,bb,old.bracket_sequence);records['anchor_checks'].append(dict(**label,t=t,W=k[0],Q=k[1],status_match=True,bracket_match=True))
                        for typ,mask in [('ridge',hit),('bracket',bk)]:
                            for j,(i,l,lc,rc) in enumerate(runs(mask,valid)):
                                records['response_windows'].append(dict(**label,t=t,W=k[0],Q=k[1],role=role,criterion=typ,window=j,first_positive=float(amps[i]),last_positive=float(amps[l]),lower_negative=float(amps[i-1]) if lc=='bounded' else None,upper_negative=float(amps[l+1]) if rc=='bounded' else None,left_status=lc,right_status=rc,positive_samples=l-i+1))
                    for role in ('never','older_loss'):
                        for dw in (0,1):
                            pairs=[(hits[k],hits[c]) for ro,d,k,c in pairsets[t] if ro==role and d==dw];v=[(x,y) for x,y in pairs if x[1] and y[1]];both=[(x,y) for x,y in v if x[0] and y[0]];records['paired_summary'].append(dict(**label,t=t,control_class=role,max_delta_W=dw,pairs=len(pairs),valid_pairs=len(v),recent_hits=sum(x[0] for x,y in v),control_hits=sum(y[0] for x,y in v),recent_only=sum(x[0] and not y[0] for x,y in v),control_only=sum(y[0] and not x[0] for x,y in v),both_hit=len(both),median_log_first_hit_ratio=float(np.median([math.log(x[3]/y[3]) for x,y in both if x[3]>0 and y[3]>0])) if both else None))
                    after=evaluate(ev,keys,ix,sc,r,t);assert base[t].equals(after);records['static_return_controls'].append(dict(**label,t=t,identical=True))
                print('AUDIT',label,'localized scans',sum(len(x) for x in selected.values()),flush=True)
    limits=['Static geometry only: t is a sampled homotopy parameter, not physical time or history. Perturbing energy changes graph metric even with alpha fixed.','Structural support includes any nonzero dependency in the full stencil; cancellation can make actual response zero. Global spectral reference can affect other squares.','Pilot matching is outcome-proximal and conditional on no crossing at either sign of the pilot; it is not causal or proof of scar. Same-W and adjacent-W are separate overlapping analyses; older-loss is not a virgin control.','Positive windows consist of consecutive sampled hits. No continuous threshold or topology certificate; narrower unresolved windows may exist. Invalid support is not a negative result.','No common support or zero paired responses does not establish equality. Greedy matching, repeated observations and residual confounding prevent independent statistical inference.','No physical relaxation time or solver-admissibility inferred; original h1 boundary lock only.']
    for k,v in records.items():
        if v:pd.DataFrame(v).to_csv(out/(k+'.csv'),index=False)
    seq=records['response_sequences'];ps=records['paired_summary'];report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',scope='smoke' if a.smoke else 'full',source_points_sha256=sha(raw),parent_manifests=man,parent_hashes_verified=counts,points=len(E),locked_exact_nullity=116,configs=configs,weights=times,amplitudes=[float(x) for x in amps],amplitudes_exact=[str(x) for x in amps],pilot=float(PILOT),witnesses=list(vecs),rows={k:len(v) for k,v in records.items()},limitations=limits)
    stat=dict(recent_scans=sum(x['role']=='recent' for x in seq),recent_hits=sum(x['role']=='recent' and x['ridge_detected'] for x in seq),recent_multiple_windows=sum(x['role']=='recent' and x['windows_fine']>1 for x in seq),recent_new_hits_vs_parent=sum(x['role']=='recent' and x['windows_parent']==0 and x['ridge_detected'] for x in seq),recent_nonmonotone=sum(x['role']=='recent' and x['nonmonotone'] for x in seq))
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'scientific_summary.json').write_text(json.dumps(dict(**report,findings=stat,paired_summary=ps,source_tables=[k+'.csv' for k,v in records.items() if v]),indent=2)+'\n')
    lines=['# Population Geometry v39 — Scientific report',f"Scope: {report['scope']}; classification: {report['classification']}",'','## Localized response and window refinement']+[f'- {k}: {v}' for k,v in stat.items()]+['','## Paired susceptibility (separate control strata; repeated observations)','| Alpha | h/r | t | Witness | Sign | Class | ΔW | Valid pairs | Recent hits | Control hits |','|---|---|---|---|---|---|---|---:|---:|---:|']+['| {alpha} | {h}/{r} | {t} | {witness} | {sign} | {control_class} | {max_delta_W} | {valid_pairs} | {recent_hits} | {control_hits} |'.format(**x) for x in ps]+['','## Limitations']+['- '+v for v in limits]
    (out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(lines)+'\n');(out/'csv_dictionary.json').write_bytes((Path(__file__).resolve().parent.parent/'csv_dictionary.json').read_bytes());augment(out);(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(dict(**report,findings=stat),indent=2),flush=True)
if __name__=='__main__':main()
