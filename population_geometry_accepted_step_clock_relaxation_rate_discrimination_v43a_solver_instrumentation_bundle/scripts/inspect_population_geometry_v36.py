#!/usr/bin/env python3
"""Covariant competition and local ridge extraction failure attribution (discrete only)."""
import argparse, csv, io, json, math
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import numpy as np
import pandas as pd
from auth_v36 import load
from parent_reference import sha
from energy_reference_v27 import exact_case
from inspect_population_geometry_v29 import dot
from inspect_population_geometry_v34 import jet, ridges
from inspect_population_geometry_v35 import fields, area_field, selftest35

# Covectors are represented as columns in the normalized chart (W,Q).
def geometry_jet(ev,ix,d,sc):
    dz,Z=jet(ev['height'],ix,d,*sc[:2]); G=np.eye(2)[None]+dz[:,:,None]*dz[:,None,:]
    inv=np.linalg.inv(G); A=np.linalg.inv(np.linalg.cholesky(G))
    return dz,Z,G,inv,A

def white(df,H,gj):
    dz,Z,G,inv,A=gj
    corr=np.einsum('ni,nij,nj->n',df,inv,dz)
    Hc=H-corr[:,None,None]*Z
    return np.einsum('nij,nj->ni',A,df), A@Hc@A.transpose(0,2,1)

def sqnorm(x): return np.sum(x*x,axis=-1)
def cosine(u,v):
    dotv=np.sum(u*v,axis=1); den=np.sqrt(sqnorm(u)*sqnorm(v)); c=np.full(len(u),np.nan); np.divide(dotv,den,out=c,where=den>0);return dotv,c

def competition(u,v):
    p,c=cosine(u,v); den=np.sqrt(np.sum(u*u)*np.sum(v*v)); ok=np.isfinite(c)
    return dict(cosine_global=float(p.sum()/den) if den else None, fraction_negative=float(np.mean(p<0)), median_local_cosine=float(np.median(c[ok])) if ok.any() else None, rms_density=float(np.sqrt(np.mean(sqnorm(u)))),rms_area=float(np.sqrt(np.mean(sqnorm(v)))),rms_combined=float(np.sqrt(np.mean(sqnorm(u+v)))))

# Classification follows the v34 extraction rule with exclusive priority, plus independent corner margins.
LABELS=['ridge','nonnegative_concavity','weak_concavity','small_eigengap','incoherent_eigenline','ambiguous_zero','no_crossing','multiple_crossings','degenerate_tangent']
def square_index(keys):
    look={k:i for i,k in enumerate(keys)}; sq=[]; ids=[]
    for w,q in keys:
        ks=[(w,q),(w+1,q),(w+1,q+1),(w,q+1)]
        if all(k in look for k in ks):sq.append((w,q));ids.append([look[k] for k in ks])
    return np.array(sq,int).reshape(-1,2),np.array(ids,int).reshape(-1,4)

def spectral(df,H,gj):
    lam,V=np.linalg.eigh(H); u=V[:,:,0]; A=gj[-1]; dz=gj[0]
    uc=np.einsum('nji,nj->ni',A,u); U=np.column_stack((uc,np.sum(uc*dz,axis=1)));U/=np.linalg.norm(U,axis=1)[:,None]
    return lam,u,U,np.sum(df*u,axis=1)

def classify(sp,ids,keys,ev,ix,sc,strength=1e-6,gap=1e-3):
    lam,u,U,r=sp; mag=np.max(abs(lam),axis=1);ref=max(float(np.quantile(mag,.95)),1e-300)
    l0=lam[:,0]; l1=lam[:,1];gm=(l1-l0)-gap*np.maximum(mag,ref*1e-12);cm=-l0-strength*ref
    V=U[ids]; dots=np.einsum('nki,ni->nk',V,V[:,0]); signs=np.where(dots>=0,1.,-1.); aligned=V*signs[:,:,None]
    coherence=np.minimum(np.min(abs(dots),axis=1),np.min(np.sum(aligned*np.roll(aligned,-1,axis=1),axis=2),axis=1)); rr=r[ids]*signs
    tol=64*np.finfo(float).eps*np.maximum(np.max(abs(rr),axis=1),1e-300)
    cross=rr*np.roll(rr,-1,axis=1)<0; nc=cross.sum(axis=1)
    status=np.zeros(len(ids),int)
    tests=[np.any(l0[ids]>=0,axis=1),np.any(cm[ids]<=0,axis=1),np.any(gm[ids]<=0,axis=1),coherence<.5,np.any(abs(rr)<=tol[:,None],axis=1),nc==0,nc!=2]
    for k,test in enumerate(tests,1):status[(status==0)&test]=k
    # Reproduce the final v34 tangent degeneracy guard (rare).
    for i in np.flatnonzero(status==0):
        ps=[]; ns=[]
        for a in np.flatnonzero(cross[i]):
            b=(a+1)%4; f=rr[i,a]/(rr[i,a]-rr[i,b]); ia,ib=ids[i,a],ids[i,b]
            pos=(1-f)*np.array(keys[ia])+f*np.array(keys[ib]); z=(1-f)*ev['height'][ix[ia,0]]+f*ev['height'][ix[ib,0]];n=(1-f)*ev['normal'][ix[ia,0]]+f*ev['normal'][ix[ib,0]]; ns.append(n/np.linalg.norm(n));ps.append(np.r_[pos/np.array(sc[:2]),z])
        n=ns[0]+ns[1]; n/=np.linalg.norm(n);v=ps[1]-ps[0];v-=n*np.dot(n,v)
        if np.linalg.norm(v)==0:status[i]=8
    return status,cm[ids].min(1),gm[ids].min(1),coherence,nc,ref

def selftest36():
    selftest35();u=np.array([[1.,0.],[0.,2.]]);v=-u;assert abs(competition(u,v)['cosine_global']+1)<1e-14
    # log Hessian differs from Hessian(F)/F by outer gradient, even on a flat graph.
    a=np.array([[1.,2.]]);B=np.array([[[-3.,0.],[0.,1.]]]);H=B+a[:,:,None]*a[:,None,:];assert not np.allclose(np.linalg.eigvalsh(H),np.linalg.eigvalsh(B))
    J=np.array([[1.2,.3],[-.2,.8]]);G=np.array([[2.,.4],[.4,1.3]]);p=np.array([.6,.2]);q=np.array([-.7,.8]);assert np.isclose(p@np.linalg.solve(G,q),(J.T@p)@np.linalg.solve(J.T@G@J,J.T@q))
    print('V36 SELF TEST PASS: metric contraction and log/raw Hessian distinction',flush=True)

def main():
    p=argparse.ArgumentParser()
    for i in (1,*range(28,36)):p.add_argument('--parent-v'+str(i),default='population_geometry_v'+str(i))
    p.add_argument('--out-dir',default='population_geometry_v36');p.add_argument('--self-test',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--baseline-only',action='store_true');a=p.parse_args();selftest36()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    ctx=load(a);E,U,C,roots,cases,geos,scales,st,man,counts,raw,parentdata=[ctx[k] for k in ('E','U','C','roots','cases','geos','scales','st','man','counts','raw','parentdata')]
    print('AUTHENTICATED',counts,'points',len(E),flush=True)
    alphas=[1.,1.375,2.] if a.smoke else sorted(set(np.r_[np.arange(.5,2.001,.125),np.arange(1.25,1.501,.025),np.arange(1.5,2.001,.05)].round(6)))
    configs=[(1,1)] if a.smoke else [(1,1),(1,2),(2,1),(2,2)]
    weights=[0,.5,.625,.675,.725,.75,1] if a.smoke else np.linspace(0,1,41).tolist()
    summaries=[];comp_rows=[];events=[];local=[];checks=[];replays=[];boundaries=[];wrows=[]
    def prep(alpha,h,d,ev):
        sc=(scales[0],scales[1],scales[2]/alpha);g=geos[h];keys,ix=st[h,d];ok=np.all((ev['density'][ix]>0)&(ev['area_ratio'][ix]>0)&(ev['abs_holonomy'][ix]>0),axis=1);keys=[k for k,b in zip(keys,ok) if b];ix=ix[ok];gj=geometry_jet(ev,ix,d,sc)
        ld=np.log(ev['density']);la=np.log(ev['area_ratio']);lo=np.log(ev['abs_holonomy']);gd,Hd=jet(ld,ix,d,*sc[:2]);ga,Ha=jet(la,ix,d,*sc[:2]);go,Ho=jet(lo,ix,d,*sc[:2]);u,B=white(gd,Hd,gj);v,Ca=white(ga,Ha,gj);w,Bo=white(go,Ho,gj)
        sq,ids=square_index(keys);return sc,g,keys,ix,gj,gd,ga,u,v,B,Ca,w,Bo,sq,ids
    def audit(alpha,h,d,ev,ts,witness='',amp=0,sign=0,detail=True):
        sc,g,keys,ix,gj,gd,ga,u,v,B,Ca,w,Bo,sq,ids=prep(alpha,h,d,ev);tag=dict(alpha=float(alpha),h=h,r=d,witness=witness,amplitude=amp,sign=sign)
        comp_rows.append(dict(**tag,nodes=len(ix),**{'chart_'+k:z for k,z in competition(gd,ga).items()},**{'metric_'+k:z for k,z in competition(u,v).items()},gradient_identity_max=float(np.max(abs(w-u-v))),hessian_identity_max=float(np.max(abs(Bo-B-Ca)))))
        if detail:
            dotv,cs=cosine(u,v)
            if alpha in (1.,1.375,2.):
                local.extend(dict(**tag,W=k[0],Q=k[1],metric_dot=float(dotv[i]),metric_cosine=float(cs[i]) if np.isfinite(cs[i]) else None,density_norm=float(np.linalg.norm(u[i])),area_norm=float(np.linalg.norm(v[i]))) for i,k in enumerate(keys))
        prev=None;prevt=None;prevU=None
        for t in ts:
            f=area_field(ev,t);df,H=jet(f,ix,d,*sc[:2]);a0,H0=white(df,H,gj);fc=f[ix[:,0]];b=u+t*v;S=B+t*Ca;R=S+b[:,:,None]*b[:,None,:];rawsp=spectral(a0,H0,gj);logsp=spectral(b,S,gj);recsp=spectral(b,R,gj)
            base,cm,gm,co,nc,ref=classify(rawsp,ids,keys,ev,ix,sc);logstat,*_=classify(logsp,ids,keys,ev,ix,sc);recstat,*_=classify(recsp,ids,keys,ev,ix,sc)
            relaxed,*_=classify(rawsp,ids,keys,ev,ix,sc,1e-8,1e-5);strict,*_=classify(rawsp,ids,keys,ev,ix,sc,1e-4,1e-2)
            l0=rawsp[0][:,0]; lam=rawsp[0];vec=rawsp[1];theta=np.degrees(np.arccos(np.clip(abs(np.sum(rawsp[1]*recsp[1],axis=1)),0,1)));err=np.linalg.norm(H0/fc[:,None,None]-R,axis=(1,2));den=np.maximum(np.linalg.norm(H0/fc[:,None,None],axis=(1,2)),1e-300)
            # Rayleigh contributions in the direct raw-Hessian minimum eigenline; normalized by F.
            qD=np.einsum('ni,nij,nj->n',vec,B,vec);qA=t*np.einsum('ni,nij,nj->n',vec,Ca,vec);qG=np.sum(vec*b,axis=1)**2;re=l0/fc-qD-qA-qG
            row=dict(**tag,t=float(t),squares=len(sq),**{label:int(np.sum(base==i)) for i,label in enumerate(LABELS)},ridge_relaxed=int(np.sum(relaxed==0)),ridge_strict=int(np.sum(strict==0)),ridge_log=int(np.sum(logstat==0)),ridge_reconstructed=int(np.sum(recstat==0)),raw_reconstructed_square_agreement=float(np.mean(base==recstat)),raw_log_square_agreement=float(np.mean(base==logstat)),median_relative_chain_error=float(np.median(err/den)),max_relative_chain_error=float(np.max(err/den)),median_raw_reconstructed_eigenline_angle_deg=float(np.median(theta)),p95_raw_reconstructed_eigenline_angle_deg=float(np.quantile(theta,.95)),median_rayleigh_density=float(np.median(qD)),median_rayleigh_area=float(np.median(qA)),median_rayleigh_gradient_square=float(np.median(qG)),max_rayleigh_residual=float(np.max(abs(re))))
            if prev is not None:
                lost=(prev==0)&(base!=0);new=(prev!=0)&(base==0);turn=np.degrees(np.arccos(np.clip(abs(np.sum(rawsp[1]*prevU,axis=1)),0,1)));row.update(lost_squares=int(lost.sum()),gained_squares=int(new.sum()),median_eigenline_step_deg=float(np.median(turn)))
                if detail:
                    for i in np.flatnonzero(lost|new):
                        jj=ids[i];events.append(dict(**tag,t_from=float(prevt),t_to=float(t),W=int(sq[i,0]),Q=int(sq[i,1]),from_status=LABELS[prev[i]],to_status=LABELS[base[i]],concavity_margin=float(cm[i]),eigengap_margin=float(gm[i]),coherence=float(co[i]),crossings=int(nc[i]),median_eigenline_step_deg=float(np.median(turn[jj])),mean_rayleigh_density=float(np.mean(qD[jj])),mean_rayleigh_area=float(np.mean(qA[jj])),mean_rayleigh_gradient_square=float(np.mean(qG[jj])),mean_chain_rayleigh_residual=float(np.mean(re[jj]))))
            summaries.append(row);prev=base;prevt=t;prevU=rawsp[1]
            if not witness and (t in (0.,1.) or (a.smoke and t==.675)):
                ev['audit_field']=f;A=ridges(g,ev,sc,'audit_field',d,(keys,ix));actual=A[3]['segments'];assert actual==row['ridge'],(alpha,h,d,t,actual,row['ridge']);checks.append(dict(**tag,t=float(t),inherited_segments=actual,classified_segments=row['ridge']))
        print('AUDIT',alpha,h,d,witness or 'nominal',amp,sign,'metric cosine',comp_rows[-1]['metric_cosine_global'],flush=True)
    for alpha in alphas:
        for h in sorted(set(h for h,d in configs)):
            sc=(scales[0],scales[1],scales[2]/alpha);ev=fields(geos[h],sc)
            for hh,d in configs:
                if hh!=h:continue
                # Dense area homotopy at anchors and sign-change window; other alpha samples only endpoints.
                ts=weights if a.smoke or alpha in (.5,1.,2.) or 1.25<=alpha<=1.5 else [0.,1.]
                audit(alpha,h,d,ev,ts)
    if not a.baseline_only:
        wt=pd.read_csv(io.BytesIO(parentdata[33]['exact_witnesses.csv']),dtype={'direction_exact':str});witnesses={name:{(int(t.W),int(t.Q)):F(t.direction_exact) for t in gg.itertuples()} for name,gg in wt.groupby('witness')}
        if a.smoke:witnesses={k:v for k,v in witnesses.items() if k.endswith('_strong')}
        for name,x in witnesses.items():
            assert set(x)==set(U) and all(dot(t,x)==0 for t in C);vec=np.array([float(x[k]) for k in U]);wrows.extend(dict(witness=name,W=k[0],Q=k[1],direction_exact=str(x[k])) for k in U)
            for amp in ([F(1,10**6)] if a.smoke else [F(1,10**8),F(1,10**6)]):
                for sign in (-1,1):
                    ep={**E,**{k:E[k]+sign*amp*x[k] for k in U}}
                    for key,(cell,_) in cases.items():
                        old=roots[key];rec=dict(witness=name,amplitude=float(amp),sign=sign,W_lo=key[0],W_hi=key[1],q_stride=key[2],method=key[3]);new=exact_case(*key,cell,ep,'raw');sh=[new['root']-old['root']]+[u-v for u,v in zip(new['pair'],old['pair'])]+[u-v for u,v in zip(new['projected'],old['projected'])];rec.update(all_nine_roots_exact=not any(sh),beta_change_exact=str(new['beta']-old['beta']));replays.append(rec);assert not any(sh)
                    for alpha in ([1.] if a.smoke else [1.,2.]):
                        for h in ([1] if a.smoke else [1,2]):
                            sc=(scales[0],scales[1],scales[2]/alpha);g=geos[h];ev=fields(g,sc,vec,sign*float(amp));ev0=fields(g,sc);bn=np.unique(g['bd'][:,1:]);nd=float(np.max(abs(ev['node_normal'][bn]-ev0['node_normal'][bn])));assert h!=1 or nd<1e-14;boundaries.append(dict(alpha=alpha,h=h,witness=name,amplitude=float(amp),sign=sign,boundary_normal_max=nd));audit(alpha,h,h,ev,[0.,.5,.625,.75,1.],name,float(amp),sign,False)
    records=dict(competition_summary=comp_rows,ridge_attribution=summaries,square_transitions=events,local_competition=local,extractor_checks=checks,root_replay=replays,boundary_replay=boundaries,exact_witnesses=wrows)
    for name,rr in records.items():
        if rr:pd.DataFrame(rr).to_csv(out/(name+'.csv'),index=False)
    limits=['W discrete, Q not time; metric is scaled energy graph, not physical kinetic metric.','Global metric cosine uses equal sample weights, not intrinsic area integration; local cosine and chart control are reported.','Covariant finite differences approximate smooth tensors; raw/log ridge criteria differ. Chain rule discrepancy is measured, not suppressed.','Square transitions are local extraction events, not tracked feature extinction or certified bifurcations. Exclusive failure priority is procedural; multiple causes can coexist.','Counts depend on stencil support; compare like resolutions. Threshold variants change only strength/gap.','Original h=1 boundary locked; h=2 not inherited. No solver-admissibility certificate.','Dense parameter grid remains sampled; no continuous interval certificate.']
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',scope='smoke' if a.smoke else 'baseline' if a.baseline_only else 'full',source_points_sha256=sha(raw),parent_manifests=man,parent_hashes_verified=counts,points=len(E),locked_exact_nullity=116,alphas=alphas,resolutions=configs,weights=weights,root_replays=len(replays),exact_root_replays=sum(z['all_nine_roots_exact'] for z in replays),limitations=limits)
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');transition_counts=Counter((z['alpha'],z['h'],z['r'],z['t_from'],z['t_to'],z['from_status'],z['to_status']) for z in events); transition_summary=[dict(alpha=k[0],h=k[1],r=k[2],t_from=k[3],t_to=k[4],from_status=k[5],to_status=k[6],count=v) for k,v in sorted(transition_counts.items())]; summary=dict(**report,competition_summary=comp_rows,ridge_attribution=summaries,transition_summary=transition_summary,extractor_checks=checks,source_tables=[k+'.csv' for k,v in records.items() if v]);(out/'scientific_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    lines=['# Population Geometry v36 — scientific report','',f"Scope: {report['scope']}. Classification: {report['classification']}.",'','## Covariant competition','', '| Alpha | h/r | Chart cosine | Metric cosine | Negative local fraction |','|---:|---|---:|---:|---:|']
    for z in comp_rows:
        if not z['witness']:lines.append('| {alpha} | {h}/{r} | {chart_cosine_global:.6g} | {metric_cosine_global:.6g} | {metric_fraction_negative:.6g} |'.format(**z))
    lines+=['','## Fixed-graph extraction attribution','', '| Alpha | h/r | t | Direct ridge squares | Relaxed | Log-only | Chain reconstructed |','|---:|---|---:|---:|---:|---:|---:|']
    for z in summaries:
        if not z['witness']:lines.append('| {alpha} | {h}/{r} | {t:.4g} | {ridge} | {ridge_relaxed} | {ridge_log} | {ridge_reconstructed} |'.format(**z))
    lines+=['','## Nominal local square transitions (repeated comparisons; not track deaths)','', '| Alpha | h/r | t from | t to | From | To | Count |','|---:|---|---:|---:|---|---|---:|'];
    for z in transition_summary:lines.append('| {alpha} | {h}/{r} | {t_from:.4g} | {t_to:.4g} | {from_status} | {to_status} | {count} |'.format(**z))
    lines+=['','## Exact root replay',f"{report['exact_root_replays']} / {report['root_replays']}",'','## Limitations']+['- '+v for v in limits];(out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(lines)+'\n');(out/'csv_dictionary.json').write_bytes((Path(__file__).resolve().parent.parent/'csv_dictionary.json').read_bytes());(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
