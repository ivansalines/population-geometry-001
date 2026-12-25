#!/usr/bin/env python3
"""Discrete normal-transport holonomy on the authenticated energy graph.
All geometry is in scaled (W,Q,E), not physical time or a solver connection.
"""
import argparse, io, json, math, sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import pandas as pd
from parent_reference import authenticated, sha
from energy_reference_v27 import source, exact_case
from inspect_population_geometry_v29 import operators, echelon, dot, matrix, exact_kernel, eligible_edges
from inspect_population_geometry_v30 import root_constraints, null_basis, stencil, spectrum, SCALES, RTOLS, AMPS

BLOCKS=((1,1),(1,2),(2,2),(1,4))

def norm(a): return np.linalg.norm(a,axis=-1)
def unit(a): return a/norm(a)[...,None]
def inner(a,b): return np.sum(a*b,axis=-1)
def angle(a,b,n): return np.arctan2(inner(n,np.cross(a,b)),inner(a,b))
def wrap(x): return np.arctan2(np.sin(x),np.cos(x))
def move(a,b,v):
    # Minimal SO(3) rotation taking normal a into normal b.
    k=np.cross(a,b); d=1+inner(a,b)
    if np.any(d<1e-10): raise ValueError('Antipodal normal pair: connection unresolved')
    t=np.cross(k,v)
    return v+t+np.cross(k,t)/d[...,None]
def frame(n):
    e=np.broadcast_to(np.array([1.,0.,0.]),n.shape)
    return unit(e-inner(e,n)[...,None]*n)
def triangle(a,b,c):
    d=inner(a,np.cross(b,c)); s=1+inner(a,b)+inner(b,c)+inner(c,a)
    return 2*np.arctan2(d,s)
def quad(n):
    a,b,c,d=np.moveaxis(n,1,0)
    return triangle(a,b,c)+triangle(a,c,d)
def quad_alt(n):
    a,b,c,d=np.moveaxis(n,1,0)
    return triangle(a,b,d)+triangle(b,c,d)
def paths(n):
    a,b,c,d=np.moveaxis(n,1,0); v=frame(a)
    p=move(b,c,move(a,b,v)); q=move(d,c,move(a,d,v))
    return angle(q,p,c), angle(frame(c),p,c), angle(frame(c),q,c), float(np.max(np.abs(inner(p,c)))) if len(n) else 0.
def flat_paths(n):
    # Deliberately flat chart connection: keep the two tangent-frame coordinates.
    # It is a control, NOT a second approximation to Levi-Civita transport.
    a,b,c,d=np.moveaxis(n,1,0); v=frame(a)
    def tr(x,y,u):
        ex,ey=frame(x),frame(y); fx,fy=np.cross(x,ex),np.cross(y,ey)
        return inner(u,ex)[...,None]*ey+inner(u,fx)[...,None]*fy
    p=tr(b,c,tr(a,b,v)); q=tr(d,c,tr(a,d,v)); return angle(q,p,c)
def tri_grad(a,b,c):
    det=inner(a,np.cross(b,c)); den=1+inner(a,b)+inner(b,c)+inner(c,a)
    return np.stack([2*(den[...,None]*x-det[...,None]*y)/(den*den+det*det)[...,None]
        for x,y in [(np.cross(b,c),b+c),(np.cross(c,a),c+a),(np.cross(a,b),a+b)]],axis=1)
def quad_grad(n):
    a,b,c,d=np.moveaxis(n,1,0); x=tri_grad(a,b,c); y=tri_grad(a,c,d)
    return np.stack([x[:,0]+y[:,0],x[:,1],x[:,2]+y[:,1],y[:,2]],axis=1)
def get_nodes(E):
    return sorted(k for k in E if all(j in E for r in stencil(*k) for j in r))
def corners(w,q): return [(w,q),(w+1,q),(w+1,q+1),(w,q+1)]
def grid(E):
    nodes=get_nodes(E); ni={k:i for i,k in enumerate(nodes)}
    cells=[k for k in nodes if all(j in ni for j in corners(*k))]
    ci=np.array([[ni[j] for j in corners(*k)] for k in cells],dtype=int)
    return nodes,cells,ci

def normal_data(E,nodes,scales):
    sw,sq,se=scales
    # Fraction subtraction happens BEFORE conversion to float.
    sl=np.array([[float(dot(r,E)) for r in stencil(*k)] for k in nodes])
    v=np.column_stack((-sw/se*sl[:,1],-sq/se*sl[:,0],np.ones(len(nodes))))
    return unit(v),v

def sensitivity(E,nodes,ci,local,U,scales,n,v):
    sw,sq,se=scales; idx=np.unique(ci[local]); mp={k:i for i,k in enumerate(idx)}
    jq=matrix([stencil(*nodes[i])[0] for i in idx],U)
    jw=matrix([stencil(*nodes[i])[1] for i in idx],U)
    dv=np.stack((-sw/se*jw,-sq/se*jq,np.zeros_like(jw)),axis=1)
    nn=n[idx]; dn=(dv-nn[:,:,None]*np.einsum('ni,nij->nj',nn,dv)[:,None,:])/norm(v[idx])[:,None,None]
    grad=quad_grad(n[ci[local]]); ic=np.array([[mp[j] for j in row] for row in ci[local]])
    # Chunk to bound memory and avoid an all-population dense Jacobian.
    out=np.zeros((len(local),len(U)))
    for i in range(0,len(local),128):
        j=i+128; out[i:j]=np.einsum('nki,nkij->nj',grad[i:j],dn[ic[i:j]])
    return out

def curvature(v,ci,scales):
    # Bilinear center Hessian approximation from graph slopes, not a certificate.
    sw,sq,se=scales; a,b,c,d=np.moveaxis(-v[ci,:2],1,0)
    g=(a+b+c+d)/4; dx=(b+c-a-d)*sw/2; dy=(c+d-a-b)*sq/2
    k=(dx[:,0]*dy[:,1]-((dx[:,1]+dy[:,0])/2)**2)/(1+inner(g,g))**2
    return k, k*np.sqrt(1+inner(g,g))/(sw*sq), dx[:,1]-dy[:,0]
def block_index(cells,h,k):
    lookup={c:i for i,c in enumerate(cells)}; bases=[]; rows=[]
    for w,q in cells:
        box=[(w+i,q+j) for i in range(h) for j in range(k)]
        if all(c in lookup for c in box): bases.append((w,q));rows.append([lookup[c] for c in box])
    return bases,np.array(rows,dtype=int).reshape(-1,h*k)
def block_boundary(n,nodes,bases,h,k):
    idx={c:i for i,c in enumerate(nodes)}
    def ns(dw,dq):return n[[idx[w+dw,q+dq] for w,q in bases]]
    a=ns(0,0); p=frame(a); q=p.copy(); old=a
    for dw,dq in [(i,0) for i in range(1,h+1)]+[(h,j) for j in range(1,k+1)]:
        new=ns(dw,dq);p=move(old,new,p);old=new
    old=a
    for dw,dq in [(0,j) for j in range(1,k+1)]+[(i,k) for i in range(1,h+1)]:
        new=ns(dw,dq);q=move(old,new,q);old=new
    return angle(q,p,old)

def selftest():
    # Spherical octant: positive orientation, known area pi/2.
    a,b,c=np.eye(3); assert abs(triangle(a,b,c)-np.pi/2)<1e-14
    for mode in ('plane','saddle','separable'):
        E={(w,q):F(2*w+3*q if mode=='plane' else (w*q if mode=='saddle' else w*w+q*q),7) for w in range(7) for q in range(8)}
        U=sorted(E); nodes,cells,ci=grid(E); sc=(6,7,10.)
        n,v=normal_data(E,nodes,sc); b=quad(n[ci]); p,*_=paths(n[ci]); assert np.max(abs(wrap(p-b)))<1e-13
        assert np.max(abs(wrap(quad_alt(n[ci])-b)))<1e-13
        assert np.max(abs(flat_paths(n[ci])))<1e-13
        if mode=='plane':assert max(abs(b))<1e-13
        elif mode=='saddle':assert np.max(b)<0
        else:assert np.min(b)>0 # Mixed energy difference zero, curvature nonzero.
        local=np.arange(len(cells)); H=sensitivity(E,nodes,ci,local,U,sc,n,v)
        x=np.sin(np.arange(len(U))); amp=F(1,10**5)
        def pert(s):return {j:E[j]+s*amp*F(float(z)) for j,z in zip(U,x)}
        pp=quad(normal_data(pert(1),nodes,sc)[0][ci]); pm=quad(normal_data(pert(-1),nodes,sc)[0][ci]);assert np.max(abs((pp-pm)/(2*float(amp))-H@x))<1e-9
        assert np.max(abs(H@np.ones(len(U))))<1e-13
        keys,ix=block_index(cells,2,2); assert np.max(abs(wrap(block_boundary(n,nodes,keys,2,2)-b[ix].sum(1))))<1e-13
    print('SELF TEST PASS: spherical area, plane, saddle, separable curved graph, flat connection, analytic derivative, block boundary',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-v1',default='population_geometry_v1');p.add_argument('--parent-v28',default='population_geometry_v28');p.add_argument('--parent-v29',default='population_geometry_v29');p.add_argument('--parent-v30',default='population_geometry_v30');p.add_argument('--out-dir',default='population_geometry_v31');p.add_argument('--self-test',action='store_true');p.add_argument('--matrix-only',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    keep28=['separable_q_factors.csv','run_report.json','kappa_postselection.csv','kappa_new_postselection.csv']
    d28,h28,m28=authenticated(a.parent_v28,keep28[0],keep28)
    d29,h29,m29=authenticated(a.parent_v29,'energy_flag_transport.csv',['run_report.json'])
    d30,h30,m30=authenticated(a.parent_v30,'operators.npz',['operators.npz','run_report.json','exact_witnesses.csv'])
    r28,r29,r30=[json.loads(d['run_report.json']) for d in (d28,d29,d30)]
    assert r29['parent_manifest']==m28 and r30['parent_v28_manifest']==m28 and r30['parent_v29_manifest']==m29
    raw=source(a.parent_v1,'points_all.csv.gz');assert all(r['source_points_sha256']==sha(raw) for r in (r28,r29,r30))
    data=pd.read_csv(io.BytesIO(raw),compression='gzip',usecols=['Winding','Numberline_Q','E','Type','geom_component','geom_branch','geom_status'],dtype={'E':str});data=data[data.Type.eq('Converged')&data.geom_component.eq(4)&data.geom_branch.eq(0)&data.geom_status.eq('eligible')]
    E={(int(r.Winding),int(r.Numberline_Q)):F(r.E) for r in data.itertuples()};assert len(E)==len(data)==15117
    factors=pd.read_csv(io.BytesIO(d28[keep28[0]]),dtype={'q_factor':str});cases,U,rows,profiles=operators(factors);US=set(U);P=rows[2];L,roots=root_constraints(cases,profiles,E,U)
    pp,pl=echelon(P),echelon(L);assert len(U)==272 and len(pp)==96 and len(pl)==88 and len(echelon(P+L))==96
    op=np.load(io.BytesIO(d30['operators.npz']),allow_pickle=False);assert np.array_equal(op['coordinates'],U)
    for key,C in [('P',P),('L',L)]:assert np.array_equal(op[key],matrix(C,U))
    spaces={}
    for name,C,piv in [('profile',P,pp),('root_only',L,pl)]:
        K,hi,lo=null_basis(C,U,len(piv));old=op['K_'+name];assert np.linalg.norm(K@K.T-old@old.T)<1e-8
        spaces[name]=(K,C,piv)
    sw,sq,se=r29['energy_graph_scales'];nodes,cells,ci=grid(E)
    affected={i for i,k in enumerate(nodes) if any(j in US for r in stencil(*k) for j in r)}
    local=np.flatnonzero(np.any(np.isin(ci,list(affected)),axis=1));localmap={v:i for i,v in enumerate(local)}
    bmaps={b:block_index(cells,*b) for b in BLOCKS}
    reports=[];baseline=[];byw=[];spectra=[];ranks=[];mat={};allbase=[];witnesses={};blockbase={};check=[]
    print('AUTHENTICATED',len(h28),len(h29),len(h30),'nodes',len(nodes),'cells',len(cells),'affected',len(local),flush=True)
    for si,f in enumerate(SCALES):
        sc=(sw,sq,se*f);n,v=normal_data(E,nodes,sc);z=quad(n[ci]);pa,ab,ac,tang=paths(n[ci]);alt=quad_alt(n[ci]);fl=flat_paths(n[ci]);Kcur,area,curl=curvature(v,ci,sc)
        # Gauge check: a different initial tangent vector must yield same relative angle.
        aa,bb,cc,dd=np.moveaxis(n[ci],1,0);u=np.cross(aa,frame(aa));p1=move(bb,cc,move(aa,bb,u));p2=move(dd,cc,move(aa,dd,u));gauge=angle(p2,p1,cc)
        errors={'two_path_vs_area_max':float(np.max(abs(wrap(pa-z)))),'diagonal_change_max':float(np.max(abs(wrap(alt-z)))),'flat_control_max':float(np.max(abs(fl))),'gauge_change_max':float(np.max(abs(wrap(gauge-pa)))),'tangent_residual_max':tang}
        assert max(errors.values())<1e-11
        H=sensitivity(E,nodes,ci,local,U,sc,n,v);mat[f]=H;allbase.append(z)
        # Parent T shares coordinate order, but is a DIFFERENT observable.
        reports.append(dict(scale=f,**errors,cell_count=len(cells),affected_cells=len(local),min_rad=float(z.min()),max_rad=float(z.max()),mean_abs_rad=float(np.mean(abs(z))),negative=int(np.count_nonzero(z<-1e-14)),positive=int(np.count_nonzero(z>1e-14)),near_zero=int(np.count_nonzero(abs(z)<=1e-14)),curvature_area_rms_error=float(np.sqrt(np.mean((z-area)**2))),curvature_area_rms=float(np.sqrt(np.mean(z*z))),curvature_sign_agreement=float(np.mean(np.sign(z)==np.sign(area)))))
        for w in sorted({w for w,q in cells}):
            mask=np.array([i==w for i,j in cells]);byw.append(dict(scale=f,W=w,cells=int(mask.sum()),mean_rad=float(z[mask].mean()),mean_abs_rad=float(abs(z[mask]).mean()),positive=int(np.count_nonzero(z[mask]>1e-14)),negative=int(np.count_nonzero(z[mask]<-1e-14))))
        for b,(keys,ix) in bmaps.items():
            block=z[ix].sum(1);direct=block_boundary(n,nodes,keys,*b);err=float(np.max(abs(wrap(direct-block))));assert err<1e-11
            blockbase[f,b]=block;active=np.any(np.isin(ix,local),axis=1);ixl=ix[active];HB=np.zeros((len(ixl),len(U)))
            for i,row in enumerate(ixl):
                for j in row:
                    if j in localmap:HB[i]+=H[localmap[j]]
            baseline.append(dict(scale=f,hW=b[0],hQ=b[1],cells=len(keys),affected=int(active.sum()),mean_abs_rad=float(abs(block).mean()),mean_abs_per_unit_cell=float(abs(block).mean()/np.prod(b)),boundary_error_max=err))
            for name,(K,C,piv) in spaces.items():
                A=HB@K;s,Vh,rs,ref=spectrum(A)
                for i,sv in enumerate(s):spectra.append(dict(scale=str(f),hW=b[0],hQ=b[1],space=name,operator='holonomy',index=i+1,singular_value=sv))
                for tol,r in zip(RTOLS,rs):ranks.append(dict(scale=str(f),hW=b[0],hQ=b[1],space=name,operator='holonomy',relative_tolerance=tol,rank=r,nullity=K.shape[1]-r,domain=K.shape[1],sigma_max=ref,sigma_min=float(s[-1]) if len(s)==K.shape[1] else 0.))
                if f==1. and b==(1,1):
                    for label,vec in [('strongest_holonomy',Vh[0]),('weakest_holonomy',Vh[-1])]:witnesses[name+'__'+label]=(exact_kernel(K@vec,piv,U),C)
                    T=op['T_1']@K;J=np.vstack([T,A]);sj,_,rj,refj=spectrum(J)
                    for tol,r in zip(RTOLS,rj):ranks.append(dict(scale=str(f),hW=1,hQ=1,space=name,operator='roll_plus_holonomy',relative_tolerance=tol,rank=r,nullity=K.shape[1]-r,domain=K.shape[1],sigma_max=refj,sigma_min=float(sj[-1])))
        if not a.matrix_only:
            pd.DataFrame(dict(W=[w for w,q in cells],Q=[q for w,q in cells],holonomy_rad=z,two_path_rad=pa,path_WQ_angle=ab,path_QW_angle=ac,alt_diagonal_rad=alt,gaussian_curvature=Kcur,curvature_area_proxy=area,mixed_gradient_mismatch=curl,affected=np.isin(np.arange(len(cells)),local))).to_csv(out/f'cell_geometry_scale_{si}.csv.gz',index=False,compression='gzip')
    for name,(K,C,piv) in spaces.items():
        A=np.vstack([mat[f] for f in SCALES])@K;s,Vh,rs,ref=spectrum(A)
        for i,sv in enumerate(s):spectra.append(dict(scale='stacked',hW=1,hQ=1,space=name,operator='holonomy',index=i+1,singular_value=sv))
        for tol,r in zip(RTOLS,rs):ranks.append(dict(scale='stacked',hW=1,hQ=1,space=name,operator='holonomy',relative_tolerance=tol,rank=r,nullity=K.shape[1]-r,domain=K.shape[1],sigma_max=ref,sigma_min=float(s[-1]) if len(s)==K.shape[1] else 0.))
    # Compare holonomy and roll sensitivity of the eight root-only extra directions.
    K=spaces['root_only'][0];KP=spaces['profile'][0];u,s,_=np.linalg.svd(K-KP@(KP.T@K),full_matrices=False);assert np.count_nonzero(s>1e-8)==8
    extra=u[:,:8];_,_,vh=np.linalg.svd(mat[1.]@extra,full_matrices=False);witnesses['root_only__profile_active_extra']=(exact_kernel(extra@vh[0],pl,U),L)
    def save(name,rec):pd.DataFrame(rec).to_csv(out/(name+'.csv'),index=False)
    for name,rec in [('connection_controls',reports),('holonomy_by_winding',byw),('block_geometry',baseline),('rank_sweep',ranks),('singular_values',spectra)]:save(name,rec)
    summary=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',source_points_sha256=sha(raw),parent_v28_manifest=m28,parent_v29_manifest=m29,parent_v30_manifest=m30,parent_hashes_verified=[len(h28),len(h29),len(h30)],nodes=len(nodes),elementary_cells=len(cells),affected_cells=len(local),coordinates=len(U),profile_nullity=176,root_nullity=184,matrix_only=a.matrix_only,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Discrete normal connection of the scaled energy graph; W is discrete, Q not time.','Central differences require all neighbor nodes; no bridges across missing or excluded samples.','Holonomy is a connection-dependent geometric observable; flat chart control is not a physical alternative.','Normal spherical area and minimal rotation agree for this geodesic normal polygon; triangulations are not independent physical measurements.','Gaussian curvature area is an approximation, not an equality or continuum certificate.','Numerical rank depends on tolerance and chosen Euclidean input norm; solver admissibility not established.','Block sums use overlapping blocks and do not imply independent measurements; scale stacking is sensitivity control.'])
    if not a.matrix_only:
        wt=pd.read_csv(io.BytesIO(d30['exact_witnesses.csv']),dtype={'direction_exact':str})
        for name,g in wt.groupby('witness'):
            if name in ('root_only__profile_active_extra','root_only__weakest_roll_response','profile__roll_active'):
                x={(int(r.W),int(r.Q)):F(r.direction_exact) for r in g.itertuples()};assert set(x)==US;witnesses['v30__'+name]=(x,L)
        wr=[];replay=[];response=[];edge=[]
        affected_idx=np.unique(ci[local]); idx={k:i for i,k in enumerate(affected_idx)};lc=np.array([[idx[k] for k in row] for row in ci[local]]);ln=[nodes[i] for i in affected_idx]
        for name,(x,C) in witnesses.items():
            assert all(dot(r,x)==0 for r in C+L);vec=np.array([float(x[k]) for k in U]);pres=all(dot(r,x)==0 for r in P)
            for k in U:wr.append(dict(witness=name,W=k[0],Q=k[1],direction_exact=str(x[k]),profile_exact=pres,root_constraint_exact=True))
            for amp in AMPS:
                perturb={sgn:{**E,**{k:E[k]+sgn*amp*x[k] for k in U}} for sgn in (-1,1)}
                for sgn,ep in perturb.items():
                    for key,(cell,_) in cases.items():
                        rec=dict(witness=name,amplitude=float(amp),sign=sgn,W_lo=key[0],W_hi=key[1],q_stride=key[2],method=key[3]);old=roots[key]
                        try:
                            new=exact_case(*key,cell,ep,'raw');sh=[new['root']-old['root']]+[u-v for u,v in zip(new['pair'],old['pair'])]+[u-v for u,v in zip(new['projected'],old['projected'])];assert not any(sh);rec.update(valid=True,all_nine_roots_exact=True,beta_change_exact=str(new['beta']-old['beta']))
                        except (ValueError,ZeroDivisionError) as exc:rec.update(valid=False,reason=str(exc),all_nine_roots_exact=False)
                        replay.append(rec)
                for si,f in enumerate(SCALES):
                    sc=(sw,sq,se*f);base=allbase[si][local];rp={sgn:wrap(quad(normal_data(ep,ln,sc)[0][lc])-base) for sgn,ep in perturb.items()};fd=(rp[1]-rp[-1])/(2*float(amp));pred=mat[f]@vec;err=norm(fd-pred);pr=norm(pred)
                    response.append(dict(witness=name,scale=f,amplitude=float(amp),predicted_holonomy_l2=float(pr),centered_fd_l2=float(norm(fd)),relative_fd_error=float(err/pr) if pr>1e-15 else None,absolute_fd_error=float(err),roll_derivative_l2=float(norm(op[f'T_{si}']@vec)),signed_holonomy_change=float(rp[1].sum()),absolute_holonomy_change=float(abs(rp[1]).sum()),even_response_l2=float(norm((rp[1]+rp[-1])/2))))
                    for j,dp,dm,df,pr1 in zip(local,rp[1],rp[-1],fd,pred):edge.append(dict(witness=name,scale=f,amplitude=float(amp),W=cells[j][0],Q=cells[j][1],delta_plus=dp,delta_minus=dm,centered_derivative=df,predicted_derivative=pr1))
        for name,rec in [('exact_witnesses',wr),('root_replay',replay),('witness_holonomy_summary',response),('witness_cell_response',edge)]:save(name,rec)
        for key in keep28[-2:]:(out/key).write_bytes(d28[key])
        np.savez_compressed(out/'operators.npz',coordinates=np.array(U),cells=np.array(cells),affected_cell_indices=local,**{f'H_{i}':mat[f] for i,f in enumerate(SCALES)},**{f'K_{n}':v[0] for n,v in spaces.items()})
        summary.update(witnesses=len(witnesses),root_replays=len(replay),valid_root_replays=sum(r['valid'] for r in replay))
    (out/'run_report.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
