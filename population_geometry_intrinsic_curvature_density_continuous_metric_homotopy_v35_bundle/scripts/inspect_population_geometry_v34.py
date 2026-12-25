#!/usr/bin/env python3
"""Covariant height-ridge extraction on the scaled energy graph; discrete diagnostic."""
import argparse, io, json, math
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as F
import numpy as np
import pandas as pd
from parent_reference import authenticated, sha
from energy_reference_v27 import source, exact_case
from inspect_population_geometry_v29 import operators, echelon, dot
from inspect_population_geometry_v30 import root_constraints, stencil, SCALES
from inspect_population_geometry_v33 import geometry, evaluate

FIELDS=('abs_holonomy','abs_gaussian_proxy')
# Chart order W,Q. Derivatives use normalized W,Q; output coordinates are raw cell-center indices.
def jet(v,idx,d,sw,sq):
    z=v[idx[:,0]]; a,b,c,e,pp,pm,mp,mm=(v[idx[:,i]] for i in range(1,9))
    x=d/sw; y=d/sq
    grad=np.stack(((a-b)/(2*x),(c-e)/(2*y)),axis=1)
    H=np.empty((len(z),2,2)); H[:,0,0]=(a+b-2*z)/x**2; H[:,1,1]=(c+e-2*z)/y**2
    H[:,0,1]=H[:,1,0]=(pp-pm-mp+mm)/(4*x*y)
    return grad,H

def stencil_index(g,d):
    # Entire derivative box must exist and belong to the same component, including intermediate cells.
    offsets=[(0,0),(d,0),(-d,0),(0,d),(0,-d),(d,d),(d,-d),(-d,d),(-d,-d)]
    ids=[]; keys=[]; look=g['ei']; comp=g['comp']
    for i,(w,q) in enumerate(g['cells']):
        if all((w+a,q+b) in look and comp[look[w+a,q+b]]==comp[i] for a in range(-d,d+1) for b in range(-d,d+1)):
            keys.append((w,q)); ids.append([look[w+a,q+b] for a,b in offsets])
    return keys,np.asarray(ids,int).reshape(-1,9)

def eigensystem(df,H,dz,Z,flat=False):
    # Graph metric G=I+dz dz^T and Gamma^k_ij=G^{-1}dz[k] Z_ij.
    G=np.broadcast_to(np.eye(2),(len(df),2,2)).copy()
    if not flat: G+=dz[:,:,None]*dz[:,None,:]
    inv=np.linalg.inv(G); correction=np.einsum('ni,nij,nj->n',df,inv,dz) if not flat else np.zeros(len(df))
    cov=H-correction[:,None,None]*Z
    L=np.linalg.cholesky(G); A=np.linalg.inv(L); S=A@cov@A.transpose(0,2,1)
    lam,V=np.linalg.eigh(S); u=np.einsum('nij,nj->ni',A.transpose(0,2,1),V[:,:,0]); t=np.einsum('nij,nj->ni',A.transpose(0,2,1),V[:,:,1]);
    return lam,u,t,np.einsum('ni,ni->n',df,u),G

def ridges(g,ev,sc,field,d,st,flat=False,gap=1e-3,strength=1e-6):
    keys,idx=st; sw,sq,se=sc
    if not len(keys):return [],[],set(),[]
    df,H=jet(ev[field],idx,d,sw,sq); dz,Z=jet(ev['height'],idx,d,sw,sq)
    lam,u,t,r,G=eigensystem(df,H,dz,Z,flat)
    mag=np.max(np.abs(lam),axis=1); ref=max(float(np.quantile(mag,.95)),1e-300)
    elig=(lam[:,0]<-strength*ref)&((lam[:,1]-lam[:,0])>gap*np.maximum(mag,ref*1e-12))
    # Physical tangent embedding; signs of eigenvectors are arbitrary. A local anchor aligns the line field.
    U=np.column_stack((u,np.sum(u*dz,axis=1))) if not flat else np.column_stack((u,np.zeros(len(u))))
    U/=np.linalg.norm(U,axis=1)[:,None]
    look={k:i for i,k in enumerate(keys)}; seg=[]; squares=set(); ambiguous=0; rejected=0; edges_seen=set()
    for w,q in keys:
        ks=[(w,q),(w+1,q),(w+1,q+1),(w,q+1)]
        if not all(k in look for k in ks):continue
        squares.add((w,q)); ii=np.array([look[k] for k in ks]);
        if not np.all(elig[ii]):continue
        # All pairwise orientations around the square must be coherent, not merely anchor aligned.
        dots=U[ii]@U[ii[0]]; signs=np.where(dots>=0,1.,-1.); aligned=U[ii]*signs[:,None]
        if np.min(np.abs(dots))<.5 or any(np.dot(aligned[a],aligned[(a+1)%4])<.5 for a in range(4)):
            rejected+=1;continue
        rr=r[ii]*signs; zz=[]
        tol=64*np.finfo(float).eps*max(float(np.max(abs(rr))),1e-300)
        if np.any(abs(rr)<=tol):ambiguous+=1;continue
        for a,b in ((0,1),(1,2),(2,3),(3,0)):
            if rr[a]*rr[b]<0:
                f=rr[a]/(rr[a]-rr[b]); p=(1-f)*np.array(ks[a],float)+f*np.array(ks[b],float)+.5
                edge=tuple(sorted((ks[a],ks[b]))); z=(1-f)*ev['height'][idx[ii[a],0]]+f*ev['height'][idx[ii[b],0]]
                n=(1-f)*ev['normal'][idx[ii[a],0]]+f*ev['normal'][idx[ii[b],0]];n/=np.linalg.norm(n)
                zz.append((edge,p,z,n))
        if len(zz)==0:continue
        if len(zz)!=2:ambiguous+=1;continue
        a,b=zz; v=np.array([(b[1][0]-a[1][0])/sw,(b[1][1]-a[1][1])/sq,b[2]-a[2]])
        # Tangent must be approximately in the weak-curvature direction; store, not force, alignment.
        normal=a[3]+b[3];normal/=np.linalg.norm(normal); tangent=v-normal*np.dot(normal,v); nt=np.linalg.norm(tangent)
        if nt==0:continue
        tangent/=nt
        strong=aligned.mean(0); strong/=np.linalg.norm(strong)
        seg.append(dict(square=(w,q),edges=(a[0],b[0]),p0=a[1],p1=b[1],z0=a[2],z1=b[2],n0=a[3],n1=b[3],mid=(a[1]+b[1])/2,length=float(np.linalg.norm(v)),lambda_min=float(lam[ii,0].mean()),lambda_max=float(lam[ii,1].mean()),transverse_alignment=float(abs(np.dot(tangent,strong))),component=int(g['comp'][idx[ii[0],0]])))
    # Shared-edge connection: no branches or missing-cell bridges. Direction is increasing Q, then W.
    by=defaultdict(list)
    for i,s in enumerate(seg):
        for e in s['edges']:by[e].append(i)
    links=defaultdict(list)
    for e,ii in by.items():
        if len(ii)==2:
            a,b=ii;links[a].append(b);links[b].append(a)
    seen=set(); tracks=[]
    for start in sorted(range(len(seg)),key=lambda i:(len(links[i])==2,i)):
        if start in seen:continue
        tr=[]; cur=start
        while cur not in seen:
            seen.add(cur);tr.append(cur); nxt=[j for j in links[cur] if j not in seen]
            if not nxt:break
            cur=nxt[0]
        # Orient each nonclosed track by increasing Q of its ends (not per-segment flips).
        if len(tr)>1 and tuple(seg[tr[0]]['mid'][::-1])>tuple(seg[tr[-1]]['mid'][::-1]):tr.reverse()
        tracks.append(tr)
    meta=dict(derivative_nodes=len(keys),eligible_nodes=int(elig.sum()),squares=len(squares),segments=len(seg),tracks=len(tracks),longest=max(map(len,tracks),default=0),ambiguous_squares=ambiguous,line_field_rejections=rejected,hessian_reference=ref)
    return seg,tracks,squares,meta

def match(a,b,sa,sb,sc,gate=1.5):
    # Mutual nearest midpoint in RAW grid units, on common square support. No independent proof of identity.
    common=sa&sb; aa=[x for x in a if x['square'] in common]; bb=[x for x in b if x['square'] in common]
    def nearest(x,y):
        bins=defaultdict(list)
        for j,s in enumerate(y):bins[s['square']].append(j)
        out={}
        for i,s in enumerate(x):
            w,q=s['square']; opts=[]
            for dw in (-2,-1,0,1,2):
                for dq in (-2,-1,0,1,2):
                    # No shortcut across a missing square in the swept rectangle.
                    if not all((w+k,q+l) in common for k in range(min(0,dw),max(0,dw)+1) for l in range(min(0,dq),max(0,dq)+1)):continue
                    for j in bins.get((w+dw,q+dq),[]):
                        t=y[j]; dist=float(np.linalg.norm(s['mid']-t['mid']))
                        if dist<=gate:opts.append((dist,j))
            opts.sort()
            if opts and (len(opts)==1 or opts[1][0]-opts[0][0]>1e-10):out[i]=opts[0][1]
        return out
    ab=nearest(aa,bb);ba=nearest(bb,aa); rows=[]
    for i,j in ab.items():
        if ba.get(j)!=i:continue
        s,t=aa[i],bb[j];dw,dq=t['mid']-s['mid'];
        rows.append(dict(W_a=float(s['mid'][0]),Q_a=float(s['mid'][1]),W_b=float(t['mid'][0]),Q_b=float(t['mid'][1]),delta_W=float(dw),delta_Q=float(dq),chart_distance=float(np.hypot(dw/sc[0],dq/sc[1]))))
    return dict(common_squares=len(common),segments_a=len(aa),segments_b=len(bb),matched=len(rows),unmatched_a=len(aa)-len(rows),unmatched_b=len(bb)-len(rows),max_chart_distance=max((z['chart_distance'] for z in rows),default=None)),rows

def selftest():
    # Tensor covariance under a nonorthogonal linear reparametrization, independent of graph approximation.
    df=np.array([[.4,-.2]]);H=np.array([[[-3.,.4],[.4,1.]]]);dz=np.array([[.7,.3]]);Z=np.array([[[.2,.1],[.1,-.4]]]);lam,u,t,r,G=eigensystem(df,H,dz,Z)
    J=np.array([[1.2,.3],[-.2,.8]]); A=J.T@(H[0]-(df[0]@np.linalg.solve(G[0],dz[0]))*Z[0])@J; B=J.T@G[0]@J
    L=np.linalg.cholesky(B);Li=np.linalg.inv(L);assert np.allclose(lam[0],np.linalg.eigvalsh(Li@A@Li.T),atol=1e-12)
    keys=[(w,q) for w in range(10) for q in range(12) if q!=6];g=dict(cells=keys,ei={k:i for i,k in enumerate(keys)},comp=np.array([int(q>6) for w,q in keys])); w,q=np.array(keys).T
    ev={'height':np.zeros(len(w)),'normal':np.tile([0.,0.,1.],(len(w),1)),'abs_holonomy':20-(w-(3.13+.1*q))**2}
    s,t,_,m=ridges(g,ev,(1,1,1),'abs_holonomy',1,stencil_index(g,1));assert len(s)>0 and len(t)==2 and max(abs(z['mid'][0]-(3.63+.1*(z['mid'][1]-.5))) for z in s)<1e-10
    ev['abs_holonomy']=w.astype(float);assert not ridges(g,ev,(1,1,1),'abs_holonomy',1,stencil_index(g,1))[0]
    print('SELF TEST PASS: tensor covariance, tilted quadratic ridge, missing-slice separation, monotone field',flush=True)

def catalogue(seg,tracks,sc,tag):
    sr=[];tr=[];sw,sq,se=sc
    for ti,ids in enumerate(tracks):
        pts=np.array([seg[i]['mid'] for i in ids]);z=np.array([(seg[i]['z0']+seg[i]['z1'])/2 for i in ids]); diff=np.diff(pts,axis=0); ang=np.degrees(np.arctan2(diff[:,0]/sw,diff[:,1]/sq)) if len(diff) else []
        tr.append(dict(**tag,track=ti,segments=len(ids),W_start=float(pts[0,0]),Q_start=float(pts[0,1]),W_end=float(pts[-1,0]),Q_end=float(pts[-1,1]),height_change=float(z[-1]-z[0]),median_oriented_angle_deg=float(np.median(ang)) if len(ang) else None,total_length=sum(seg[i]['length'] for i in ids),closed=len(ids)>2 and bool(set(seg[ids[0]]['edges'])&set(seg[ids[-1]]['edges']))))
        for step,i in enumerate(ids):
            s=seg[i];sr.append(dict(**tag,track=ti,step=step,square_W=s['square'][0],square_Q=s['square'][1],W0=float(s['p0'][0]),Q0=float(s['p0'][1]),W1=float(s['p1'][0]),Q1=float(s['p1'][1]),height0=s['z0'],height1=s['z1'],length=s['length'],lambda_min=s['lambda_min'],lambda_max=s['lambda_max'],transverse_alignment=s['transverse_alignment'],component=s['component']))
    return sr,tr

def main():
    p=argparse.ArgumentParser()
    for i in (1,28,29,30,31,32,33):p.add_argument('--parent-v'+str(i),default='population_geometry_v'+str(i))
    p.add_argument('--out-dir',default='population_geometry_v34');p.add_argument('--self-test',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--baseline-only',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    keep={28:['separable_q_factors.csv','run_report.json'],29:['run_report.json'],30:['run_report.json'],31:['run_report.json'],32:['operators.npz','run_report.json'],33:['run_report.json','exact_witnesses.csv']};anchors={28:'separable_q_factors.csv',29:'energy_flag_transport.csv',30:'operators.npz',31:'witness_holonomy_summary.csv',32:'witness_flux_summary.csv',33:'nominal_points.csv'}
    parentdata={};r={};man={};counts={}
    for i in keep:parentdata[i],hh,man[i]=authenticated(getattr(a,'parent_v'+str(i)),anchors[i],keep[i]);r[i]=json.loads(parentdata[i]['run_report.json']);counts[i]=len(hh)
    assert r[29]['parent_manifest']==man[28]
    for i in (30,31):
        for j in range(28,i):assert r[i]['parent_v'+str(j)+'_manifest']==man[j]
    for i in (32,33):assert all(r[i]['parent_manifests'][str(j)]==man[j] for j in range(28,i))
    raw=source(a.parent_v1,'points_all.csv.gz');assert all(t['source_points_sha256']==sha(raw) for t in r.values());df=pd.read_csv(io.BytesIO(raw),compression='gzip',usecols=['Winding','Numberline_Q','E','Type','geom_component','geom_branch','geom_status'],dtype={'E':str});df=df[df.Type.eq('Converged')&df.geom_component.eq(4)&df.geom_branch.eq(0)&df.geom_status.eq('eligible')];E={(int(t.Winding),int(t.Numberline_Q)):F(t.E) for t in df.itertuples()};assert len(E)==len(df)==15117
    factors=pd.read_csv(io.BytesIO(parentdata[28]['separable_q_factors.csv']),dtype={'q_factor':str});cases,U,rows,profiles=operators(factors);L,roots=root_constraints(cases,profiles,E,U);US=set(U);op=np.load(io.BytesIO(parentdata[32]['operators.npz']),allow_pickle=False);assert np.array_equal(op['coordinates'],U)
    geos={h:geometry(E,h,U) for h in (1,2)};g1=geos[1];assert np.array_equal(op['cells'],g1['cells']) and np.array_equal(op['boundary'],g1['bd']);G=[{j:t for j,t in rr.items() if j in US} for i in np.unique(g1['bd'][:,1:]) for rr in stencil(*g1['nodes'][i])];C=L+[rr for rr in G if rr];assert len(echelon(C))==156
    for g in geos.values():
        em=np.zeros((len(g['nodes']),len(U)));ix={k:i for i,k in enumerate(U)}
        for i,k in enumerate(g['nodes']):
            if k in ix:em[i,ix[k]]=1
        g['energy_direction']=em
    scales=r[29]['energy_graph_scales'];st={(h,d):stencil_index(g,d) for h,g in geos.items() for d in (1,2)}
    print('AUTHENTICATED',counts,'points',len(E),'locked nullity',len(U)-len(echelon(C)),flush=True)
    summaries=[];segments=[];tracks=[];persistence=[];matches=[];replays=[];flux=[];wrows=[]
    base={};evs={};configs=[(float(f),h,d,field) for f in SCALES for h in (1,2) for d in (1,2) for field in FIELDS]
    if a.smoke:configs=[(1.,1,1,'abs_holonomy'),(1.,2,1,'abs_holonomy')]
    def evaluate_ridge(f,h,d,field,ev,flat=False,gap=1e-3,strength=1e-6):
        sc=(scales[0],scales[1],scales[2]*f);return ridges(geos[h],ev,sc,field,d,st[h,d],flat,gap,strength)
    def tag(f,h,d,field,metric='graph',gap=1e-3,strength=1e-6):return dict(scale=f,normal_stencil=h,hessian_radius=d,field=field,metric=metric,gap_threshold=gap,strength_threshold=strength)
    def compare_rows(A,B,sc,ta,tb,kind,extra=None,detail=False):
        if not A[3] or not B[3]:return
        stat,rr=match(A[0],B[0],A[2],B[2],sc);label=dict(comparison=kind,**{k+'_a':v for k,v in ta.items()},**{k+'_b':v for k,v in tb.items()},**(extra or {}));persistence.append(dict(**label,**stat))
        if detail:matches.extend(dict(**label,**row) for row in rr)
    for f,h,d,field in configs:
        sc=(scales[0],scales[1],scales[2]*f);key=(f,h)
        if key not in evs:evs[key]=evaluate(geos[h],sc)
        ev=evs[key]; A=evaluate_ridge(f,h,d,field,ev);base[f,h,d,field]=A;ta=tag(f,h,d,field);summaries.append(dict(stage='nominal',witness='',amplitude=0,sign=0,**ta,**A[3]));sr,tr=catalogue(A[0],A[1],sc,ta);segments+=sr;tracks+=tr
        for metric,gap,strength in [('flat',1e-3,1e-6),('graph',1e-2,1e-5),('graph',1e-4,1e-7)]:
            B=evaluate_ridge(f,h,d,field,ev,metric=='flat',gap,strength);tb=tag(f,h,d,field,metric,gap,strength);summaries.append(dict(stage='control',witness='',amplitude=0,sign=0,**tb,**B[3]));compare_rows(A,B,sc,ta,tb,'metric' if metric=='flat' else 'threshold')
        print('NOMINAL',f,h,d,field,A[3],flush=True)
    for k,A in base.items():
        f,h,d,field=k;sc=(scales[0],scales[1],scales[2]*f)
        for kk,kind in [((f,2,d,field),'normal_stencil'),((f,h,2,field),'hessian_radius'),((2.,h,d,field),'energy_scale'),((1.,h,d,field),'energy_scale')]:
            if kk not in base or kk<=k or (kind=='normal_stencil' and h!=1) or (kind=='hessian_radius' and d!=1):continue
            compare_rows(A,base[kk],sc,tag(*k),tag(*kk),kind,detail=True)
    if not a.baseline_only:
        wt=pd.read_csv(io.BytesIO(parentdata[33]['exact_witnesses.csv']),dtype={'direction_exact':str});witnesses={name:{(int(t.W),int(t.Q)):F(t.direction_exact) for t in gg.itertuples()} for name,gg in wt.groupby('witness')};assert len(witnesses)==6
        if a.smoke:witnesses={k:v for k,v in witnesses.items() if k.endswith('_strong')}
        for name,x in witnesses.items():
            assert set(x)==US and all(dot(t,x)==0 for t in C);vec=np.array([float(x[k]) for k in U]);wrows.extend(dict(witness=name,W=k[0],Q=k[1],direction_exact=str(x[k])) for k in U)
            for amp in ([F(1,10**6)] if a.smoke else [F(1,10**8),F(1,10**6)]):
                for sign in (-1,1):
                    ep={**E,**{k:E[k]+sign*amp*x[k] for k in U}};extra=dict(witness=name,amplitude=float(amp),sign=sign)
                    for key,(cell,_) in cases.items():
                        old=roots[key];rec=dict(**extra,W_lo=key[0],W_hi=key[1],q_stride=key[2],method=key[3]);
                        try:
                            new=exact_case(*key,cell,ep,'raw');sh=[new['root']-old['root']]+[u-v for u,v in zip(new['pair'],old['pair'])]+[u-v for u,v in zip(new['projected'],old['projected'])];rec.update(valid=True,all_nine_roots_exact=not any(sh),beta_change_exact=str(new['beta']-old['beta']))
                        except (ValueError,ZeroDivisionError) as exc:rec.update(valid=False,reason=str(exc),all_nine_roots_exact=False)
                        replays.append(rec)
                    perturb={}
                    for k,A in base.items():
                        f,h,d,field=k;sc=(scales[0],scales[1],scales[2]*f);g=geos[h]
                        if (f,h) not in perturb:
                            ev=evaluate(g,sc,vec,sign*float(amp));perturb[f,h]=ev;bdn=np.unique(g['bd'][:,1:]); nd=float(np.max(abs(ev['node_normal'][bdn]-evs[f,h]['node_normal'][bdn])));assert h!=1 or nd<1e-14;flux.append(dict(**extra,scale=f,normal_stencil=h,boundary_normal_max=nd))
                        B=evaluate_ridge(f,h,d,field,perturb[f,h]);ta=tag(*k);summaries.append(dict(stage='replay',**extra,**ta,**B[3]));compare_rows(A,B,sc,ta,ta,'perturbation',extra,True)
                    print('REPLAY',extra,flush=True)
    records={'ridge_summary':summaries,'nominal_segments':segments,'nominal_tracks':tracks,'persistence_summary':persistence,'matched_segments':matches,'root_replay':replays,'boundary_replay':flux,'exact_witnesses':wrows}
    for name,rr in records.items():
        if rr:pd.DataFrame(rr).to_csv(out/(name+'.csv'),index=False)
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',source_points_sha256=sha(raw),parent_manifests=man,parent_hashes_verified=counts,points=len(E),locked_exact_nullity=116,smoke=a.smoke,baseline_only=a.baseline_only,configurations=len(configs),root_replays=len(replays),valid_root_replays=sum(t['valid'] for t in replays),exact_root_replays=sum(t['all_nine_roots_exact'] for t in replays),limitations=['Covariant continuum formula approximated on a discrete W,Q chart; no nonlinear reparametrization convergence certificate.','Normal stencil and Hessian radius are separate resolution controls, not physical length scales. Energy scaling changes the graph metric.','Absolute curvature fields can be nonsmooth at zero; inherited nominal negative holonomy region is not a universal guarantee.','Ridge extraction uses conservative local eigenline sign alignment and linear edge crossings, rejects ambiguous squares; no exhaustive topology certificate.','Mutual-nearest segment matches are geometric proxies, not feature identities or dynamical transport.','Frontier lock applies to original h=1 nodes; h=2 has distinct boundary.','No solver-admissibility or relocated equilibrium; Q not time.'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n')
    # Scientific result index, separate from execution/provenance report. Includes full per-configuration counts, not raw geometry.
    summary=dict(classification=report['classification'],scope='smoke' if a.smoke else 'baseline' if a.baseline_only else 'full',nominal= [x for x in summaries if x['stage']=='nominal'],persistence=persistence,root_replays=report['root_replays'],exact_root_replays=report['exact_root_replays'],source_tables=[name+'.csv' for name,rr in records.items() if rr],limitations=report['limitations'])
    (out/'scientific_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    dictionary=Path(__file__).resolve().parent.parent/'csv_dictionary.json';(out/'csv_dictionary.json').write_bytes(dictionary.read_bytes())
    lines=['# Population Geometry v34 — scientific results','',f"Scope: {summary['scope']}. Classification: {report['classification']}.",'','## Nominal covariant ridges','', '| Energy scale | Normal stencil | Hessian radius | Field | Segments | Tracks | Longest |','|---:|---:|---:|---|---:|---:|---:|']
    for x in summary['nominal']:lines.append('| {scale} | {normal_stencil} | {hessian_radius} | {field} | {segments} | {tracks} | {longest} |'.format(**x))
    lines+=['','## Interpretation limits','']+['- '+v for v in report['limitations']]+['',f"Exact root replays: {report['exact_root_replays']} / {report['root_replays']}.",'See persistence_summary.csv and matched_segments.csv for common-support comparisons. No absence of a match proves a physical disappearance.']
    lines+=['','## Common-support persistence','', '| Comparison | Matched pairs / A segments / B segments |','|---|---|']
    for kind in sorted(set(x['comparison'] for x in persistence)):
        rr=[x for x in persistence if x['comparison']==kind];lines.append(f"| {kind} (sum over comparisons, not independent samples) | {sum(x['matched'] for x in rr)} / {sum(x['segments_a'] for x in rr)} / {sum(x['segments_b'] for x in rr)} |")
    (out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(lines)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
