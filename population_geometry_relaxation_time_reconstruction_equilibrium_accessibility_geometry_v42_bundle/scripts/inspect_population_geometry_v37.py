#!/usr/bin/env python3
"""Track sampled zero contours, fixed-metric homotopy derivatives and reversible reopening margins."""
import argparse, io, json, math
from pathlib import Path
from collections import defaultdict, Counter
from fractions import Fraction as F
import numpy as np
import pandas as pd
from auth_v36 import load
from parent_reference import authenticated, sha
from energy_reference_v27 import exact_case
from inspect_population_geometry_v29 import dot
from inspect_population_geometry_v34 import jet
from inspect_population_geometry_v35 import fields, area_field
from inspect_population_geometry_v36 import geometry_jet, white, spectral, classify, square_index, LABELS, selftest36


def system(ev,ix,d,sc,gj,t):
    # The derivative in t commutes with the fixed linear difference and covariant Hessian operators.
    f=area_field(ev,t); ft=f*np.log(ev['area_ratio'])
    a,H=white(*jet(f,ix,d,*sc[:2]),gj); b,K=white(*jet(ft,ix,d,*sc[:2]),gj)
    sp=spectral(a,H,gj); lam,u,U,S=sp
    v=np.stack((-u[:,1],u[:,0]),axis=1)
    gap=lam[:,1]-lam[:,0]; coeff=np.divide(np.einsum('ni,nij,nj->n',v,K,u),-gap,out=np.full(len(u),np.nan),where=gap>0)
    direct=np.sum(b*u,axis=1); rotation=np.sum(a*v,axis=1)*coeff
    return sp,direct,rotation


def local_geometry(vals,xy,inv):
    # Bilinear interpolation on square corner order (00,10,11,01).
    x,y=xy; w=np.array([(1-x)*(1-y),x*(1-y),x*y,(1-x)*y])
    a,b,c,d=vals
    g=np.array([(b-a)*(1-y)+(c-d)*y,(d-a)*(1-x)+(c-b)*x])
    return w,g


def crossings(rr):
    result=[]
    for i in range(4):
        j=(i+1)%4
        if rr[i]*rr[j]<0:result.append((i,j,rr[i]/(rr[i]-rr[j])))
    return result


def selftest():
    selftest36()
    r=np.array([-.3,.7,.7,-.3]); rr=crossings(r); assert len(rr)==2 and np.isclose(rr[0][2],.3)
    w,g=local_geometry(r,(.3,.5),np.eye(2));assert abs(w@r)<1e-15 and np.allclose(g,[1,0])
    # Moving zero of S=x-t: normal velocity +1, invariant vector under sign reversal.
    for sign in (-1,1):
        grad=sign*g; rate=-sign; assert np.allclose(-rate*grad/(grad@grad),[1,0])
    # Symmetric matrix eigenvector derivative test.
    H=np.array([[-2.,.3],[.3,1.]]); K=np.array([[.4,.7],[.7,-.2]]); l,V=np.linalg.eigh(H);u,v=V.T
    pred=v*(v@K@u)/(l[0]-l[1]); eps=1e-6
    p=np.linalg.eigh(H+eps*K)[1][:,0];m=np.linalg.eigh(H-eps*K)[1][:,0]
    assert np.allclose(pred,(p*np.sign(p@u)-m*np.sign(m@u))/(2*eps),atol=1e-8)
    print('V37 SELF TEST PASS: moving zero, sign gauge, analytic eigenline derivative',flush=True)


def main():
    p=argparse.ArgumentParser()
    for i in (1,*range(28,37)):p.add_argument('--parent-v'+str(i),default='population_geometry_v'+str(i))
    p.add_argument('--out-dir',default='population_geometry_v37');p.add_argument('--self-test',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--baseline-only',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    ctx=load(a);E,U,C,roots,cases,geos,scales,st,man,counts,raw,parentdata=[ctx[k] for k in ('E','U','C','roots','cases','geos','scales','st','man','counts','raw','parentdata')]
    data,hh,m=authenticated(a.parent_v36,'square_transitions.csv',['run_report.json','ridge_attribution.csv']); rep=json.loads(data['run_report.json']);assert all(rep['parent_manifests'][str(i)]==man[i] for i in man) and rep['source_points_sha256']==sha(raw);man[36]=m;counts[36]=len(hh)
    parent=pd.read_csv(io.BytesIO(data['ridge_attribution.csv']));parent=parent[parent.witness.isna()]
    print('AUTHENTICATED',counts,'points',len(E),flush=True)
    summaries=[]; segrows=[]; events=[]; matches=[]; reopening=[]; reversals=[]; checks=[]; replay=[]; boundaries=[]; trackrows=[]
    def audit(alpha,h,d,ev,ts,witness='',amp=0.,sign=0):
        sc=(scales[0],scales[1],scales[2]/alpha);keys,ix=st[h,d];ok=np.all((ev['density'][ix]>0)&(ev['area_ratio'][ix]>0)&(ev['abs_holonomy'][ix]>0),axis=1);keys=[k for k,b in zip(keys,ok) if b];ix=ix[ok];gj=geometry_jet(ev,ix,d,sc);sq,ids=square_index(keys); tag=dict(alpha=alpha,h=h,r=d,witness=witness,amplitude=amp,sign=sign)
        corners=np.array([[0,0],[1,0],[1,1],[0,1]],float); scale=np.array(sc[:2]); edgecount=Counter(tuple(sorted((int(j[k]),int(j[(k+1)%4])))) for j in ids for k in range(4))
        prev=None; old={};oldtracks={};old_t=None;oldU=None;active={};saved={};ever=np.zeros(len(ids),bool)
        for t in ts:
            sp,dtf,dte=system(ev,ix,d,sc,gj,t); lam,u,U0,S=sp;status,cm,gm,co,nc,ref=classify(sp,ids,keys,ev,ix,sc)
            # Local gauge alignment. Velocity vector is gauge invariant; signed normal speed is not.
            signs=np.where(np.einsum('nki,ni->nk',U0[ids],U0[ids[:,0]])>=0,1.,-1.);rr=S[ids]*signs;ff=dtf[ids]*signs;ee=dte[ids]*signs
            # dimensionless signed bracket clearance: positive if all four corners share sign,
            # negative if bracketed. Not a physical opening width.
            denom=np.maximum(np.max(abs(rr),axis=1),1e-300);clear=np.maximum(np.min(rr,axis=1),-np.max(rr,axis=1))/denom
            if prev is not None:
                lost=np.flatnonzero((prev==0)&(status!=0)); gained=np.flatnonzero((prev!=0)&(status==0))
                for i in lost:active[int(i)]=float(t)
                for i in gained:
                    if int(i) in active:reopening.append(dict(**tag,W=int(sq[i,0]),Q=int(sq[i,1]),loss_t=active.pop(int(i)),return_t=float(t),kind='forward_reappearance'))
                for i in np.r_[lost,gained]:events.append(dict(**tag,t_from=old_t,t_to=t,W=int(sq[i,0]),Q=int(sq[i,1]),from_status=LABELS[prev[i]],to_status=LABELS[status[i]],clearance=float(clear[i]),concavity_margin=float(cm[i]),eigengap_margin=float(gm[i])))
            else:lost=gained=[]
            for i,lt in active.items():
                if status[i]!=6:continue
                # nearest corner zero under a local first-order reversal in t; not an actual reopening certificate.
                rate=ff[i]+ee[i]; delta=np.divide(rr[i],rate,out=np.full(4,np.inf),where=rate!=0); back=delta[delta>0]; pred=float(back.min()) if len(back) else None
                reopening.append(dict(**tag,W=int(sq[i,0]),Q=int(sq[i,1]),loss_t=lt,return_t=None,kind='vacated_no_crossing',t=float(t),elapsed_t=float(t-lt),clearance=float(clear[i]),backward_corner_zero_estimate=pred))
            current={}; edges=defaultdict(list);vlist=[];errlist=[];termF=[];termE=[]
            for i in np.flatnonzero(status==0):
                jj=ids[i]; cs=crossings(rr[i]); assert len(cs)==2
                pts=[]; es=[]
                for k,l,f in cs:
                    pts.append((1-f)*corners[k]+f*corners[l]);es.append(tuple(sorted((int(jj[k]),int(jj[l])))))
                mid=np.mean(pts,axis=0);w,g=local_geometry(rr[i],mid,None);grad=g*scale; inv=np.einsum('n,nij->ij',w,gj[3][jj]);ng2=float(grad@inv@grad);sf=float(w@ff[i]);se=float(w@ee[i]);dt=sf+se
                velocity=-(dt/ ng2)*(inv@grad) if ng2>0 and np.isfinite(dt) else np.full(2,np.nan)
                pos=(sq[i]+.5+mid)/scale; speed=float(abs(dt)/np.sqrt(ng2)) if ng2>0 else np.nan
                # The segment midpoint need not lie on the bilinear zero contour; record its residual.
                row=dict(**tag,t=float(t),W=int(sq[i,0]),Q=int(sq[i,1]),W_mid=float(pos[0]*scale[0]),Q_mid=float(pos[1]*scale[1]),edge0=str(es[0]),edge1=str(es[1]),boundary_endpoints=sum(edgecount[e]==1 for e in es),S_mid=float(w@rr[i]),S_mid_relative=float(abs(w@rr[i])/denom[i]),grad_metric_norm=float(np.sqrt(ng2)),S_t_field=sf,S_t_eigenline=se,S_t_total=dt,velocity_W=float(velocity[0]*scale[0]),velocity_Q=float(velocity[1]*scale[1]),metric_speed=speed,concavity_margin=float(cm[i]),eigengap_margin=float(gm[i]))
                segrows.append(row); current[int(i)]=(pos,velocity,es,pts,cs,rr[i].copy(),row);vlist.append(speed);termF.append(abs(sf));termE.append(abs(se))
                for e in es:edges[e].append(int(i))
                # Same-edge crossing displacement (no nearest-neighbor identity claim).
                if prev is not None and int(i) in old:
                    o=old[int(i)];
                    for k,e in enumerate(es):
                        if e not in o[2]:continue
                        j=o[2].index(e);a0,b0,f0=o[4][j];oldjj=ids[i];oldsign=np.where(np.einsum('ki,i->k',oldU[oldjj],oldU[oldjj[0]])>=0,1.,-1.)
                        # Stored analytic edge rates in previous state, sign aligned to that square.
                        R=o[5];D=o[7];den=R[a0]-R[b0];fd=(D[a0]*den-R[a0]*(D[a0]-D[b0]))/(den*den)
                        pred=fd*(t-old_t)*(corners[b0]-corners[a0]);actual=pts[k]-o[3][j];err=float(np.linalg.norm((actual-pred)/scale));errlist.append(err)
                        matches.append(dict(**tag,t_from=old_t,t_to=t,W=int(sq[i,0]),Q=int(sq[i,1]),edge=str(e),actual_dW=float(actual[0]),actual_dQ=float(actual[1]),predicted_dW=float(pred[0]),predicted_dQ=float(pred[1]),normalized_chart_error=err))
                current[int(i)]=current[int(i)]+(ff[i]+ee[i],)
            # Connected segments via common crossed edge; track overlap is a sampled correspondence only.
            links=defaultdict(set)
            for e,ii in edges.items():
                if len(ii)==2:links[ii[0]].add(ii[1]);links[ii[1]].add(ii[0])
            tracks=[];seen=set()
            for k in current:
                if k in seen:continue
                todo=[k];part=set()
                while todo:
                    j=todo.pop()
                    if j in seen:continue
                    seen.add(j);part.add(j);todo.extend(links[j]-seen)
                tracks.append(part)
            nexttracks={j:part for j,part in enumerate(tracks)}
            for j,part in nexttracks.items():
                shared=[(k,len(part&v)) for k,v in oldtracks.items() if part&v]; near=[]
                if oldtracks:
                    coords={tuple(sq[k]) for k in part}; neigh={(w+dw,q+dq) for w,q in coords for dw,dq in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]}
                    near=[k for k,v in oldtracks.items() if any(tuple(sq[i]) in neigh for i in v)]
                trackrows.append(dict(**tag,t=t,track=j,segments=len(part),boundary_endpoints=sum(current[i][6]['boundary_endpoints'] for i in part),W_min=int(min(sq[i,0] for i in part)),W_max=int(max(sq[i,0] for i in part)),Q_min=int(min(sq[i,1] for i in part)),Q_max=int(max(sq[i,1] for i in part)),previous_overlap_tracks=len(shared),previous_adjacent_tracks=len(near),max_overlap=max([n for k,n in shared],default=0)))
            summaries.append(dict(**tag,t=t,squares=len(ids),ridge=len(current),tracks=len(tracks),boundary_endpoints=sum(z[6]['boundary_endpoints'] for z in current.values()),lost=len(lost),gained=len(gained),vacated_no_crossing=int(sum(status[i]==6 for i in active)),median_metric_speed=float(np.nanmedian(vlist)) if vlist else None,median_abs_field_term=float(np.median(termF)) if termF else None,median_abs_eigenline_term=float(np.median(termE)) if termE else None,median_edge_prediction_error=float(np.median(errlist)) if errlist else None))
            if not witness:
                pr=parent[(parent.alpha==alpha)&(parent.h==h)&(parent.r==d)&np.isclose(parent.t,t,atol=1e-12,rtol=0)]
                if len(pr):assert len(pr)==1 and int(pr.ridge.iloc[0])==len(current);checks.append(dict(**tag,t=t,parent_count=int(pr.ridge.iloc[0]),count=len(current)))
            if t in (ts[0],ts[len(ts)//2],ts[-1]):saved[float(t)]=(status.copy(),S.copy(),U0.copy())
            prev=status;old=current;oldtracks=nexttracks;old_t=float(t);oldU=U0
        # Reverse sweep controls: identical state evaluation, no state variable in static homotopy.
        for t in sorted(saved,reverse=True):
            sp,*_=system(ev,ix,d,sc,gj,t);status,*_=classify(sp,ids,keys,ev,ix,sc);oldstat,olds,oldu=saved[t];sg=np.where(np.sum(oldu*sp[2],axis=1)>=0,1.,-1.)
            reversals.append(dict(**tag,t=t,status_changes=int(np.sum(status!=oldstat)),max_gauge_aligned_S_difference=float(np.max(abs(sp[3]*sg-olds)))))
        print('AUDIT',tag,'samples',len(ts),'segments',sum(z['ridge'] for z in summaries[-len(ts):]),flush=True)
    alphas=[1.] if a.smoke else [1.,1.375,2.]; configs=[(1,1)] if a.smoke else [(1,1),(1,2),(2,1),(2,2)]
    ts=sorted(set(np.round(np.r_[np.arange(.6,.751,.025),.625,.675,.725],8))) if a.smoke else sorted(set(np.round(np.r_[np.linspace(0,1,101),np.arange(.6,.75001,.0025),np.linspace(0,1,41)],8)))
    for alpha in alphas:
        for h,d in configs:audit(alpha,h,d,fields(geos[h],(scales[0],scales[1],scales[2]/alpha)),ts)
    if not a.baseline_only:
        wt=pd.read_csv(io.BytesIO(parentdata[33]['exact_witnesses.csv']),dtype={'direction_exact':str});witnesses={name:{(int(t.W),int(t.Q)):F(t.direction_exact) for t in gg.itertuples()} for name,gg in wt.groupby('witness') if name.endswith(('_strong','_weak'))};
        for name,x in witnesses.items():
            if a.smoke and not name.endswith('_strong'):continue
            assert set(x)==set(U) and all(dot(t,x)==0 for t in C);vec=np.array([float(x[k]) for k in U]);
            for amp in ([F(1,10**6)] if a.smoke else [F(1,10**8),F(1,10**6)]):
                for sign in (-1,1):
                    ep={**E,**{k:E[k]+sign*amp*x[k] for k in U}}
                    for key,(cell,_) in cases.items():
                        oldroot=roots[key];new=exact_case(*key,cell,ep,'raw');sh=[new['root']-oldroot['root']]+[u-v for u,v in zip(new['pair'],oldroot['pair'])]+[u-v for u,v in zip(new['projected'],oldroot['projected'])];assert not any(sh);replay.append(dict(witness=name,amplitude=float(amp),sign=sign,W_lo=key[0],W_hi=key[1],q_stride=key[2],method=key[3],all_nine_roots_exact=not any(sh),beta_change_exact=str(new['beta']-oldroot['beta'])))
                    for h,d in ([(1,1)] if a.smoke else [(1,1),(2,2)]):
                        sc=tuple(scales);g=geos[h];ev=fields(g,sc,vec,sign*float(amp));ev0=fields(g,sc);bn=np.unique(g['bd'][:,1:]);nd=float(np.max(abs(ev['node_normal'][bn]-ev0['node_normal'][bn])));assert h!=1 or nd<1e-14;boundaries.append(dict(h=h,witness=name,amplitude=float(amp),sign=sign,boundary_normal_max=nd));audit(1.,h,d,ev,ts if a.smoke else np.round(np.linspace(.6,.75,31),8).tolist(),name,float(amp),sign)
    records=dict(front_summary=summaries,zero_segments=segrows,square_events=events,edge_prediction=matches,reopening_probe=reopening,reverse_controls=reversals,parent_count_checks=checks,track_overlap=trackrows,root_replay=replay,boundary_replay=boundaries)
    for name,rows in records.items():
        if rows:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    limits=['Static F_t has no history variable; reverse controls cannot establish a physical scar.','Zero segments use linear edge crossings; midpoint bilinear residual is retained. Velocity is local interpolation, not an exact continuum transport law.','Track overlap/adjacency is a proxy, not certified identity or extinction. Boundary endpoints identify derivative-support boundary, not a physical boundary.','Clearance and backward corner-zero estimate are geometric diagnostics, not an actual opening width or perturbation threshold.','No global line-field orientation assumed; velocity vector is gauge invariant, S and its partial terms have local sign gauge.','W discrete; Q and t not physical time. No solver-admissibility. Original h1 boundary lock only.']
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',scope='smoke' if a.smoke else 'baseline' if a.baseline_only else 'full',source_points_sha256=sha(raw),parent_manifests=man,parent_hashes_verified=counts,points=len(E),locked_exact_nullity=116,alphas=alphas,resolutions=configs,weights=ts,root_replays=len(replay),exact_root_replays=sum(z['all_nine_roots_exact'] for z in replay),rows={k:len(v) for k,v in records.items()},limitations=limits)
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n'); summary=dict(**report,front_summary=summaries,reverse_controls=reversals,parent_count_checks=checks,source_tables=[k+'.csv' for k,v in records.items() if v]);(out/'scientific_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    lines=['# Population Geometry v37 — Scientific report','',f"Scope: {report['scope']}; classification: {report['classification']}",'','## Zero-locus diagnostics','', '| Alpha | h/r | t | Ridge | Lost | Gained | Boundary ends |','|---:|---|---:|---:|---:|---:|---:|']
    lines+=['| {alpha} | {h}/{r} | {t:.4f} | {ridge} | {lost} | {gained} | {boundary_endpoints} |'.format(**z) for z in summaries if not z['witness']];lines+=['','## Reverse controls',f"Maximum status changes: {max(z['status_changes'] for z in reversals)}",f"Exact root replays: {report['exact_root_replays']} / {report['root_replays']}",'','## Limitations']+['- '+v for v in limits];(out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(lines)+'\n');(out/'csv_dictionary.json').write_bytes((Path(__file__).resolve().parent.parent/'csv_dictionary.json').read_bytes());(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
