#!/usr/bin/env python3
"""Boundary flux versus interior curvature redistribution on the v31 cell complex."""
import argparse, io, json, sys
from pathlib import Path
from collections import defaultdict, Counter
from fractions import Fraction as F
import numpy as np
import pandas as pd
from parent_reference import authenticated, sha
from energy_reference_v27 import source, exact_case
from inspect_population_geometry_v29 import operators, echelon, dot, matrix, exact_kernel
from inspect_population_geometry_v30 import root_constraints, null_basis, stencil, spectrum, SCALES, RTOLS, AMPS
from inspect_population_geometry_v31 import grid, normal_data, sensitivity, quad, triangle, tri_grad, move, frame, angle, wrap, norm, inner, curvature


def topology(ci):
    owner=defaultdict(list); parent=list(range(len(ci)))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,ns in enumerate(ci):
        for a,b in zip(ns,np.roll(ns,-1)):
            a,b=int(a),int(b);owner[tuple(sorted((a,b)))].append((i,a,b))
    for items in owner.values():
        if len(items)==2:
            (i,a,b),(j,c,d)=items;assert (a,b)==(d,c);parent[root(j)]=root(i)
        elif len(items)!=1:raise ValueError('Nonmanifold edge')
    keys=sorted({root(i) for i in range(len(ci))});mp={k:i for i,k in enumerate(keys)}
    comp=np.array([mp[root(i)] for i in range(len(ci))]); boundary=sorted((int(comp[i]),a,b) for items in owner.values() if len(items)==1 for i,a,b in items)
    balance=Counter()
    for c,a,b in boundary:balance[c,a]+=1;balance[c,b]-=1
    assert not any(balance.values())
    return comp,np.array(boundary,dtype=int)

def group_sum(x,g,n):
    out=np.zeros((n,)+x.shape[1:]);np.add.at(out,g,x);return out

def edge_area(n,edges):
    a,b=n[edges[:,1]],n[edges[:,2]];p=np.broadcast_to([0.,0.,1.],a.shape)
    return triangle(p,a,b)

def edge_phase(n,edges):
    a,b=n[edges[:,1]],n[edges[:,2]];return angle(frame(b),move(a,b,frame(a)),b)

def boundary_derivative(n,v,nodes,edges,U,sc):
    ids=np.unique(edges[:,1:]);idx={j:i for i,j in enumerate(ids)}
    sw,sq,se=sc;jq=matrix([stencil(*nodes[j])[0] for j in ids],U);jw=matrix([stencil(*nodes[j])[1] for j in ids],U)
    dv=np.stack((-sw/se*jw,-sq/se*jq,np.zeros_like(jq)),axis=1);nn=n[ids]
    dn=(dv-nn[:,:,None]*np.einsum('ni,nij->nj',nn,dv)[:,None,:])/norm(v[ids])[:,None,None]
    a,b=n[edges[:,1]],n[edges[:,2]];p=np.broadcast_to([0.,0.,1.],a.shape);g=tri_grad(p,a,b)
    return np.einsum('ni,nij->nj',g[:,1],dn[[idx[j] for j in edges[:,1]]])+np.einsum('ni,nij->nj',g[:,2],dn[[idx[j] for j in edges[:,2]]])

def directional(cells,z,k,v,ci,sc,si):
    # Matched adjacent cells; no interpolation and no bridging over gaps.
    lookup={c:i for i,c in enumerate(cells)};rows=[];local=[]
    for field,x in [('abs_holonomy',abs(z)),('abs_gaussian_proxy',abs(k))]:
        for w,q in cells:
            i=lookup[w,q];j=lookup.get((w+1,q));l=lookup.get((w,q+1))
            if j is not None and l is not None:
                dw=(x[j]-x[i])*sc[0];dq=(x[l]-x[i])*sc[1]
                # Gradient angle from increasing Q toward increasing W; a contour is perpendicular.
                a=np.degrees(np.arctan2(dw,dq)); contour=np.degrees(np.arctan2(-dq*np.sign(dw),abs(dw))) if dw!=0 else np.nan; local.append(dict(scale=SCALES[si],field=field,W=w,Q=q,dW=dw,dQ=dq,gradient_angle_deg=a,contour_angle_deg=contour,graph_slope_W=float((-v[ci[i],0]).mean()),graph_slope_Q=float((-v[ci[i],1]).mean())))
        for axis,delta in [('W',(1,0)),('Q',(0,1))]:
            pairs=[(i,lookup[w+delta[0],q+delta[1]]) for i,(w,q) in enumerate(cells) if (w+delta[0],q+delta[1]) in lookup]; a,b=np.array(pairs).T; d=x[b]-x[a]
            rows.append(dict(scale=SCALES[si],field=field,axis=axis,pairs=len(d),positive=int((d>0).sum()),negative=int((d<0).sum()),zero=int((d==0).sum()),median_delta=float(np.median(d)),mean_delta=float(d.mean())))
    return rows,local

def selftest():
    E={(w,q):F(w*q,7) for w in range(8) for q in range(9)};nodes,cells,ci=grid(E);ci=ci[[k!=(3,3) for k in cells]] # hole
    comp,bd=topology(ci);sc=(7,8,10.);n,v=normal_data(E,nodes,sc);nc=int(comp.max()+1)
    a=group_sum(quad(n[ci]),comp,nc);b=group_sum(edge_area(n,bd),bd[:,0],nc);p=group_sum(edge_phase(n,bd),bd[:,0],nc)
    assert np.max(abs(a-b))<1e-13 and np.max(abs(wrap(a-p)))<1e-13
    U=sorted(E);D=boundary_derivative(n,v,nodes,bd,U,sc);H=sensitivity(E,nodes,ci,np.arange(len(ci)),U,sc,n,v)
    assert np.max(abs(group_sum(H,comp,nc)-group_sum(D,bd[:,0],nc)))<1e-13
    x=np.sin(np.arange(len(U)));amp=F(1,10**5);pp={k:E[k]+amp*F(float(t)) for k,t in zip(U,x)};pm={k:E[k]-amp*F(float(t)) for k,t in zip(U,x)}
    fd=(edge_area(normal_data(pp,nodes,sc)[0],bd)-edge_area(normal_data(pm,nodes,sc)[0],bd))/(2*float(amp));assert np.max(abs(fd-D@x))<1e-9
    print('SELF TEST PASS: hole, oriented boundary, independent edge transport, analytic derivative',flush=True)

def main():
    p=argparse.ArgumentParser();
    for i in (1,28,29,30,31):p.add_argument('--parent-v'+str(i),default='population_geometry_v'+str(i))
    p.add_argument('--out-dir',default='population_geometry_v32');p.add_argument('--self-test',action='store_true');p.add_argument('--matrix-only',action='store_true');p.add_argument('--smoke',action='store_true',help='Only one locked witness and largest amplitude; development check, not production');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir())
    keep={28:['separable_q_factors.csv','run_report.json','kappa_postselection.csv','kappa_new_postselection.csv'],29:['run_report.json'],30:['operators.npz','run_report.json'],31:['operators.npz','run_report.json','exact_witnesses.csv']};anchors={28:'separable_q_factors.csv',29:'energy_flag_transport.csv',30:'operators.npz',31:'witness_holonomy_summary.csv'}
    d={};r={};man={};counts={}
    for i in keep:d[i],h,man[i]=authenticated(getattr(a,'parent_v'+str(i)),anchors[i],keep[i]);r[i]=json.loads(d[i]['run_report.json']);counts[i]=len(h)
    assert r[29]['parent_manifest']==man[28]
    for i in (30,31):
        for j in range(28,i):assert r[i]['parent_v'+str(j)+'_manifest']==man[j]
    raw=source(a.parent_v1,'points_all.csv.gz');assert all(t['source_points_sha256']==sha(raw) for t in r.values())
    df=pd.read_csv(io.BytesIO(raw),compression='gzip',usecols=['Winding','Numberline_Q','E','Type','geom_component','geom_branch','geom_status'],dtype={'E':str});df=df[df.Type.eq('Converged')&df.geom_component.eq(4)&df.geom_branch.eq(0)&df.geom_status.eq('eligible')]
    E={(int(t.Winding),int(t.Numberline_Q)):F(t.E) for t in df.itertuples()};assert len(E)==len(df)==15117
    factors=pd.read_csv(io.BytesIO(d[28][keep[28][0]]),dtype={'q_factor':str});cases,U,rows,profiles=operators(factors);US=set(U);P=rows[2];L,roots=root_constraints(cases,profiles,E,U)
    assert len(echelon(P))==96 and len(echelon(L))==88 and len(echelon(P+L))==96
    op30=np.load(io.BytesIO(d[30]['operators.npz']),allow_pickle=False);op31=np.load(io.BytesIO(d[31]['operators.npz']),allow_pickle=False)
    assert np.array_equal(op30['coordinates'],U) and np.array_equal(op31['coordinates'],U)
    assert np.array_equal(op30['P'],matrix(P,U)) and np.array_equal(op30['L'],matrix(L,U))
    nodes,cells,ci=grid(E);assert np.array_equal(op31['cells'],cells);local=op31['affected_cell_indices'];assert len(local)==368
    comp,bd=topology(ci);nc=int(comp.max()+1);bn=np.unique(bd[:,1:]);active_nodes={i for i in bn if any(j in US for rr in stencil(*nodes[i]) for j in rr)};active_edge=np.any(np.isin(bd[:,1:],list(active_nodes)),axis=1);be=bd[active_edge]
    G=[{j:t for j,t in rr.items() if j in US} for i in sorted(active_nodes) for rr in stencil(*nodes[i])];G=[rr for rr in G if rr]
    spaces={};struct=[]
    for name,C in [('profile',P),('root_only',L),('profile_boundary_locked',P+G),('root_boundary_locked',L+G)]:
        piv=echelon(C);K,_,_=null_basis(C,U,len(piv));spaces[name]=(K,C,piv);struct.append(dict(space=name,exact_rank=len(piv),exact_nullity=K.shape[1]))
    print('AUTHENTICATED',counts,'cells',len(cells),'components',nc,'boundary edges',len(bd),'active nodes',len(active_nodes),'active edges',len(be),'spaces',struct,flush=True)
    def save(name,rec):pd.DataFrame(rec).to_csv(out/(name+'.csv'),index=False)
    save('exact_spaces',struct);save('boundary_edges',[dict(component=c,W_start=nodes[i][0],Q_start=nodes[i][1],W_end=nodes[j][0],Q_end=nodes[j][1],affected=bool(ac)) for (c,i,j),ac in zip(bd,active_edge)])
    save('component_geometry',[dict(component=c,cells=int((comp==c).sum()),affected_cells=int((comp[local]==c).sum()),boundary_edges=int((bd[:,0]==c).sum()),affected_boundary_edges=int((be[:,0]==c).sum())) for c in range(nc)])
    scales=r[29]['energy_graph_scales'];controls=[];ranks=[];spectra=[];dirs=[];angles=[];mats={};base={};witnesses={};
    for si,f in enumerate(SCALES):
        sc=(scales[0],scales[1],scales[2]*f);n,v=normal_data(E,nodes,sc);z=quad(n[ci]);k,_,_=curvature(v,ci,sc);ar=edge_area(n,bd);ph=edge_phase(n,bd)
        cs=group_sum(z,comp,nc);bs=group_sum(ar,bd[:,0],nc);ps=group_sum(ph,bd[:,0],nc)
        H=sensitivity(E,nodes,ci,local,U,sc,n,v);assert np.max(abs(H-op31['H_'+str(si)]))<1e-11
        D=boundary_derivative(n,v,nodes,be,U,sc);B=group_sum(D,be[:,0],nc);BH=group_sum(H,comp[local],nc)
        assert np.max(abs(cs-bs))<1e-11 and np.max(abs(wrap(cs-ps)))<1e-11 and np.max(abs(B-BH))<1e-11
        counts_local=np.bincount(comp[local],minlength=nc);R=H-BH[comp[local]]/counts_local[comp[local],None] # zero-sum redistribution on affected cells
        assert np.max(abs(group_sum(R,comp[local],nc)))<1e-11
        controls.append(dict(scale=f,cell_vs_boundary_area_max=float(np.max(abs(cs-bs))),cell_vs_edge_transport_max=float(np.max(abs(wrap(cs-ps)))),derivative_max=float(np.max(abs(B-BH))),total_flux=float(cs.sum()),active_components=int(np.count_nonzero(counts_local)),boundary_gradient_exact_rank=len(echelon(G))))
        for c in range(nc):
            base.setdefault(f,{})[c]=float(cs[c])
        d1,d2=directional(cells,z,k,v,ci,sc,si);dirs+=d1;angles+=d2;mats[f]=(H,B,R,D,sc,z,ar,ph)
        for name,(K,C,piv) in spaces.items():
            for label,A in [('total_flux',B.sum(0,keepdims=True)),('component_flux',B),('interior_redistribution',R),('holonomy',H)]:
                sv,Vh,rr,ref=spectrum(A@K,reference=float(np.linalg.norm(H@K,2)))
                for t,rank in zip(RTOLS,rr):ranks.append(dict(scale=f,space=name,operator=label,relative_tolerance=t,rank=rank,nullity=K.shape[1]-rank,domain=K.shape[1],reference=ref,sigma_max=float(sv[0]),sigma_min_reported=float(sv[-1])))
                for j,s in enumerate(sv):spectra.append(dict(scale=f,space=name,operator=label,index=j+1,singular_value=s))
                if f==1 and name in ('root_only','root_boundary_locked') and label in ('component_flux','interior_redistribution'):
                    if sv[0]>1e-12:witnesses[name+'__'+label+'_strong']=(exact_kernel(K@Vh[0],piv,U),C)
                    if label=='interior_redistribution':witnesses[name+'__'+label+'_weak']=(exact_kernel(K@Vh[-1],piv,U),C)
            if f==1 and name=='root_only':
                sb,vb,rb,ref=spectrum(B@K,reference=float(np.linalg.norm(H@K,2)));N=vb[rb[-1]:].T;_,_,vh=np.linalg.svd(R@K@N,full_matrices=False)
                witnesses['root_only__linear_flux_silent']=(exact_kernel(K@N@vh[0],piv,U),C)
    # Stacked scale constraints: not independent physical observations.
    for name,(K,C,piv) in spaces.items():
        H=np.vstack([mats[f][0] for f in SCALES]);B=np.vstack([mats[f][1] for f in SCALES]);sv,vh,rr,ref=spectrum(B@K,reference=float(np.linalg.norm(H@K,2)))
        for t,rank in zip(RTOLS,rr):ranks.append(dict(scale='stacked',space=name,operator='component_flux',relative_tolerance=t,rank=rank,nullity=K.shape[1]-rank,domain=K.shape[1],reference=ref,sigma_max=float(sv[0]),sigma_min_reported=float(sv[-1])))
    for name,rec in [('boundary_controls',controls),('rank_sweep',ranks),('singular_values',spectra),('directional_trends',dirs),('directional_cells',angles)]:save(name,rec)
    contour_summary=[]
    for (f,field),g in pd.DataFrame(angles).groupby(['scale','field']):
        t=g.contour_angle_deg.dropna();contour_summary.append(dict(scale=f,field=field,cells=len(g),resolved_contours=len(t),positive_contour=int((t>0).sum()),median_contour_deg=float(t.median()),q25_deg=float(t.quantile(.25)),q75_deg=float(t.quantile(.75)),both_energy_slopes_positive=int(((g.graph_slope_W>0)&(g.graph_slope_Q>0)).sum())))
    save('contour_summary',contour_summary)
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',source_points_sha256=sha(raw),parent_manifests=man,parent_hashes_verified=counts,nodes=len(nodes),cells=len(cells),affected_cells=len(local),components=nc,boundary_edges=len(bd),affected_boundary_nodes=len(active_nodes),affected_boundary_edges=len(be),exact_spaces=struct,matrix_only=a.matrix_only,smoke=a.smoke,limitations=['W is discrete; Q is not time. Normal connection on scaled energy graph.','Boundary sums are discrete Stokes identities, not independent physics. Component flux includes all oriented boundaries, including holes; not separate hole flux.','Exact boundary locking fixes both gradient components at every boundary node; stronger than zero flux. Numerical flux kernel is first order only.','Redistribution subtracts uniform component mean on affected cells, not a physical projector.','Directional measurements are matched-cell scalar differences and normalized graph slopes; no tracked curvature ridge or dynamical trajectory.','Perturbations not solver-admissible certified; inherited affine roots only.'])
    if not a.matrix_only:
        wt=pd.read_csv(io.BytesIO(d[31]['exact_witnesses.csv']),dtype={'direction_exact':str});
        for name,g in wt.groupby('witness'):
            if name in ('root_only__weakest_holonomy','root_only__profile_active_extra','profile__weakest_holonomy'):
                witnesses['v31__'+name]=({(int(t.W),int(t.Q)):F(t.direction_exact) for t in g.itertuples()},L)
        if a.smoke:witnesses={k:v for k,v in witnesses.items() if k=='root_boundary_locked__interior_redistribution_strong'};assert len(witnesses)==1
        wr=[];replay=[];reps=[];cellresp=[];boundaryresp=[]
        ids=np.unique(np.r_[ci[local].ravel(),be[:,1:].ravel()]);mp={j:i for i,j in enumerate(ids)};ln=[nodes[j] for j in ids];lc=np.array([[mp[j] for j in row] for row in ci[local]]);le=np.array([[c,mp[i],mp[j]] for c,i,j in be]);
        for name,(x,C) in witnesses.items():
            assert all(dot(row,x)==0 for row in C+L);vec=np.array([float(x[k]) for k in U]);locked=all(dot(row,x)==0 for row in G)
            for k in U:wr.append(dict(witness=name,W=k[0],Q=k[1],direction_exact=str(x[k]),boundary_gradient_exact=locked))
            for amp in (AMPS[-1:] if a.smoke else AMPS):
                pert={s:{**E,**{k:E[k]+s*amp*x[k] for k in U}} for s in (-1,1)}
                for s,ep in pert.items():
                    for key,(cell,_) in cases.items():
                        rec=dict(witness=name,amplitude=float(amp),sign=s,W_lo=key[0],W_hi=key[1],q_stride=key[2],method=key[3]);old=roots[key]
                        try:
                            new=exact_case(*key,cell,ep,'raw');sh=[new['root']-old['root']]+[u-v for u,v in zip(new['pair'],old['pair'])]+[u-v for u,v in zip(new['projected'],old['projected'])];rec.update(valid=True,all_nine_roots_exact=not any(sh),beta_change_exact=str(new['beta']-old['beta']))
                        except (ValueError,ZeroDivisionError) as exc:rec.update(valid=False,reason=str(exc),all_nine_roots_exact=False)
                        replay.append(rec)
                for f,(H,B,R,D,sc,z,ar,ph) in mats.items():
                    for s,ep in pert.items():
                        n,_=normal_data(ep,ln,sc);dz=wrap(quad(n[lc])-z[local]);da=edge_area(n,le)-ar[active_edge];dp=wrap(edge_phase(n,le)-ph[active_edge]);flux=group_sum(dz,comp[local],nc);edge=group_sum(da,be[:,0],nc);phase=group_sum(dp,be[:,0],nc);pred=s*float(amp)*B@vec
                        reps.append(dict(witness=name,scale=f,amplitude=float(amp),sign=s,boundary_gradient_exact=locked,absolute_cell_activity=float(abs(dz).sum()),signed_cell_flux=float(flux.sum()),signed_boundary_flux=float(edge.sum()),component_flux_l2=float(norm(edge)),predicted_flux_l2=float(norm(pred)),flux_vs_boundary_max=float(np.max(abs(flux-edge))),flux_vs_transport_max=float(np.max(abs(flux-phase))),linear_flux_error_l2=float(norm(edge-pred)),interior_l2=float(norm(dz-flux[comp[local]]/np.bincount(comp[local],minlength=nc)[comp[local]]))))
                        for j,t in zip(local,dz):cellresp.append(dict(witness=name,scale=f,amplitude=float(amp),sign=s,W=cells[j][0],Q=cells[j][1],component=comp[j],delta=t))
                        for (c,i,j),t,u in zip(be,da,dp):boundaryresp.append(dict(witness=name,scale=f,amplitude=float(amp),sign=s,component=c,W_start=nodes[i][0],Q_start=nodes[i][1],W_end=nodes[j][0],Q_end=nodes[j][1],area_delta=t,phase_delta=u))
        for name,rec in [('exact_witnesses',wr),('root_replay',replay),('witness_flux_summary',reps),('witness_cell_response',cellresp),('witness_boundary_response',boundaryresp)]:save(name,rec)
        for key in keep[28][-2:]:(out/key).write_bytes(d[28][key])
        report.update(witnesses=len(witnesses),root_replays=len(replay),valid_root_replays=sum(t['valid'] for t in replay),exact_root_replays=sum(t['all_nine_roots_exact'] for t in replay))
    np.savez_compressed(out/'operators.npz',coordinates=np.array(U),cells=np.array(cells),component=comp,boundary=bd,affected_cell_indices=local,**{f'{name}_{i}':mats[f][j] for i,f in enumerate(SCALES) for j,name in enumerate(('H','B','R','D'))},**{f'K_{name}':v[0] for name,v in spaces.items()})
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
