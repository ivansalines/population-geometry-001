#!/usr/bin/env python3
"""Intrinsic curvature density and metric/area homotopies on authenticated population geometry."""
import argparse, io, json, math
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import pandas as pd
from parent_reference import authenticated, sha
from energy_reference_v27 import source, exact_case
from inspect_population_geometry_v29 import operators, echelon, dot
from inspect_population_geometry_v30 import root_constraints, stencil
from inspect_population_geometry_v33 import geometry, evaluate
from inspect_population_geometry_v34 import selftest, stencil_index, ridges, catalogue, match, jet

FIELDS=('abs_holonomy','density','abs_gaussian_proxy','area_ratio')

def fields(g,sc,x=None,amp=0):
    ev=evaluate(g,sc,x,amp); sw,sq,se=sc
    # Center gradient from the same corner normals as curvature proxy. Graph area by midpoint quadrature.
    n=ev['node_normal']; grads=-n[:,:2]/n[:,2,None]; grad=grads[g['ci']].mean(axis=1)
    ratio=np.sqrt(1+np.sum(grad**2,axis=1)); area0=1/(sw*sq); area=ratio*area0
    # Independent piecewise planar area quadrature; not an exact smooth-surface area.
    en=g['en'].copy()
    if x is not None:en+=amp*g['energy_direction']@x
    coords=np.column_stack((np.asarray(g['nodes'])[:,0]/sw,np.asarray(g['nodes'])[:,1]/sq,en/se))[g['ci']]
    def tri(a,b,c):return .5*np.linalg.norm(np.cross(coords[:,b]-coords[:,a],coords[:,c]-coords[:,a]),axis=1)
    area_a=tri(0,1,2)+tri(0,2,3);area_b=tri(0,1,3)+tri(1,2,3)
    ev.update(density=ev['abs_holonomy']/area,area_ratio=ratio,area=area,area_tri=(area_a+area_b)/2,area_diagonal_diff=area_a-area_b,area0=area0)
    ev['density_tri']=ev['abs_holonomy']/ev['area_tri']
    return ev

def area_field(ev,t):return ev['density']*ev['area_ratio']**t

def selftest35():
    selftest()
    E={(w,q):F(2*w+3*q) for w in range(7) for q in range(9)};g=geometry(E,1,[(3,4)])
    ev=fields(g,(1,1,1));assert np.allclose(ev['area_ratio'],np.sqrt(14));assert np.allclose(ev['area'],ev['area_tri']);assert np.max(ev['abs_holonomy'])<1e-14
    ev={'density':np.array([2.,3.]),'area_ratio':np.array([1.5,2.]),'abs_holonomy':np.array([3.,6.]),'area0':1.}
    assert np.allclose(area_field(ev,0),ev['density']) and np.allclose(area_field(ev,1),ev['abs_holonomy']/ev['area0'])
    print('V35 SELF TEST PASS: planar intrinsic area, diagonal agreement, area-weight endpoints',flush=True)

def main():
    p=argparse.ArgumentParser()
    for i in (1,28,29,30,31,32,33,34):p.add_argument('--parent-v'+str(i),default='population_geometry_v'+str(i))
    p.add_argument('--out-dir',default='population_geometry_v35');p.add_argument('--self-test',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--baseline-only',action='store_true');p.add_argument('--alpha-step',type=float,default=.125);a=p.parse_args();selftest35()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    keep={28:['separable_q_factors.csv','run_report.json'],29:['run_report.json'],30:['run_report.json'],31:['run_report.json'],32:['operators.npz','run_report.json'],33:['run_report.json','exact_witnesses.csv'],34:['run_report.json','ridge_summary.csv']};anchors={28:'separable_q_factors.csv',29:'energy_flag_transport.csv',30:'operators.npz',31:'witness_holonomy_summary.csv',32:'witness_flux_summary.csv',33:'nominal_points.csv',34:'ridge_summary.csv'}
    parentdata={};r={};man={};counts={}
    for i in keep:parentdata[i],hh,man[i]=authenticated(getattr(a,'parent_v'+str(i)),anchors[i],keep[i]);r[i]=json.loads(parentdata[i]['run_report.json']);counts[i]=len(hh)
    assert r[29]['parent_manifest']==man[28]
    for i in (30,31):
        for j in range(28,i):assert r[i]['parent_v'+str(j)+'_manifest']==man[j]
    for i in (32,33,34):assert all(r[i]['parent_manifests'][str(j)]==man[j] for j in range(28,i))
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
    if not (0<a.alpha_step<=.5):raise ValueError('alpha-step must be in (0,.5]')
    alphas=sorted(set(np.round(np.r_[np.arange(.5,2,a.alpha_step),.5,1,2],10)))
    configs=[(h,d) for h in (1,2) for d in (1,2)]
    if a.smoke:alphas=[.875,1.,1.125];configs=[(1,1)]
    summaries=[];segments=[];tracks=[];comparisons=[];matched=[];density_rows=[];density_summary=[];attribution=[];replays=[];boundaries=[];wrows=[]
    # Compare only adjacent homotopy values, within common support. Keep exact segment catalogues.
    def extract(g,ev,sc,h,d,field,tag,archive=True):
        A=ridges(g,ev,sc,field,d,st[h,d]); summaries.append(dict(**tag,**A[3]));
        if archive:
            sr,tr=catalogue(A[0],A[1],sc,tag);segments.extend(sr);tracks.extend(tr)
        return A
    def compare(A,B,sc,ta,tb,kind):
        stat,rr=match(A[0],B[0],A[2],B[2],sc);label=dict(comparison=kind,**{k+'_a':v for k,v in ta.items()},**{k+'_b':v for k,v in tb.items()});comparisons.append(dict(**label,**stat));matched.extend(dict(**label,**x) for x in rr)
    def tag(alpha,h,d,field,stage='nominal',t=None,witness='',amp=0,sign=0):return dict(alpha=float(alpha),energy_scale=float(1/alpha),normal_stencil=h,hessian_radius=d,field=field,stage=stage,area_weight=t,witness=witness,amplitude=amp,sign=sign)
    previous={}; anchors={}; anchor_evs={}
    for alpha in alphas:
        sc=(scales[0],scales[1],scales[2]/alpha)
        for h in sorted(set(h for h,d in configs)):
            g=geos[h];ev=fields(g,sc);w,q=np.asarray(g['cells']).T;dens=ev['density'];k=ev['abs_gaussian_proxy'];area=ev['area'];tri=ev['area_tri'];omega=ev['abs_holonomy'];valid=(dens>0)&(k>0)
            rel=np.abs(dens-k)/np.maximum(k,1e-300); ar=np.abs(area-tri)/area; rr=np.abs(ev['area_diagonal_diff'])/area
            density_summary.append(dict(alpha=float(alpha),normal_stencil=h,cells=len(w),positive_density_and_K=int(valid.sum()),median_relative_density_K=float(np.median(rel[valid])) if valid.any() else None,max_relative_density_K=float(np.max(rel[valid])) if valid.any() else None,median_relative_area_quadrature=float(np.median(ar)),max_relative_area_quadrature=float(np.max(ar)),max_relative_diagonal_difference=float(np.max(rr)),median_area_ratio=float(np.median(ev['area_ratio']))))
            density_rows.extend(dict(alpha=float(alpha),normal_stencil=h,W=int(ww),Q=int(qq),component=int(g['comp'][i]),signed_omega=float(ev['signed_holonomy'][i]),area=float(area[i]),area_tri=float(tri[i]),density=float(dens[i]),density_tri=float(ev['density_tri'][i]),abs_K=float(k[i]),area_ratio=float(ev['area_ratio'][i])) for i,(ww,qq) in enumerate(zip(w,q)))
            for hh,d in configs:
                if hh!=h:continue
                # Differential product identity in log fields. Only positive complete derivative stencils.
                keys,idx=st[h,d];ok=np.all((omega[idx]>0)&(dens[idx]>0),axis=1);ix=idx[ok]
                if len(ix):
                    go,_=jet(np.log(np.maximum(omega,1e-300)),ix,d,*sc[:2]);gd,_=jet(np.log(np.maximum(dens,1e-300)),ix,d,*sc[:2]);ga,_=jet(np.log(area),ix,d,*sc[:2]);res=go-gd-ga
                    # Euclidean component ratio is a chart diagnostic, not invariant attribution.
                    attribution.append(dict(alpha=float(alpha),normal_stencil=h,hessian_radius=d,nodes=len(ix),max_log_gradient_residual=float(np.max(abs(res))),rms_density_gradient=float(np.sqrt(np.mean(gd**2))),rms_area_gradient=float(np.sqrt(np.mean(ga**2))),rms_omega_gradient=float(np.sqrt(np.mean(go**2)))))
                current={}
                for field in FIELDS:
                    ta=tag(alpha,h,d,field);A=extract(g,ev,sc,h,d,field,ta);current[field]=(A,ta)
                    key=h,d,field
                    if key in previous:compare(previous[key][0],A,sc,previous[key][1],ta,'adjacent_alpha')
                    previous[key]=(A,ta)
                    if alpha in (.5,1.,2.) or (a.smoke and alpha==1.):anchors[alpha,h,d,field]=(A,ta);anchor_evs[alpha,h]=ev
                for f1,f2 in [('density','abs_gaussian_proxy'),('abs_holonomy','density'),('abs_holonomy','abs_gaussian_proxy')]:compare(current[f1][0],current[f2][0],sc,current[f1][1],current[f2][1],'observable')
                # Independent area quadrature feature control at inherited anchor metrics.
                if alpha in (.5,1.,2.):
                    tb=tag(alpha,h,d,'density_tri','area_quadrature_control');B=extract(g,ev,sc,h,d,'density_tri',tb)
                    compare(current['density'][0],B,sc,current['density'][1],tb,'area_quadrature')
                # Area homotopy on a fixed graph, at the three inherited scales only.
                if alpha in (.5,1.,2.):
                    last=None
                    for t in (0.,.125,.25,.375,.5,.625,.75,.875,1.):
                        ev['weighted_density']=area_field(ev,t);ta=tag(alpha,h,d,'weighted_density','area_homotopy',t)
                        A=extract(g,ev,sc,h,d,'weighted_density',ta)
                        if last:compare(last[0],A,sc,last[1],ta,'adjacent_area_weight')
                        last=A,ta
                    compare(current['abs_holonomy'][0],last[0],sc,current['abs_holonomy'][1],last[1],'area_endpoint_control')
                print('NOMINAL',alpha,h,d,{f:current[f][0][3]['segments'] for f in FIELDS},flush=True)
    # Same-field cross-resolution comparisons at the inherited alpha anchors.
    for (alpha,h,d,field),(A,ta) in anchors.items():
        sc=(scales[0],scales[1],scales[2]/alpha)
        for hh,dd,kind in [(2,d,'normal_stencil'),(h,2,'hessian_radius')]:
            if (hh,dd)==(h,d) or (alpha,hh,dd,field) not in anchors:continue
            B,tb=anchors[alpha,hh,dd,field];compare(A,B,sc,ta,tb,kind)
    if not a.baseline_only:
        wt=pd.read_csv(io.BytesIO(parentdata[33]['exact_witnesses.csv']),dtype={'direction_exact':str});witnesses={name:{(int(t.W),int(t.Q)):F(t.direction_exact) for t in gg.itertuples()} for name,gg in wt.groupby('witness')};assert len(witnesses)==6
        if a.smoke:witnesses={k:v for k,v in witnesses.items() if k.endswith('_strong')}
        for name,x in witnesses.items():
            assert set(x)==US and all(dot(t,x)==0 for t in C);vec=np.array([float(x[k]) for k in U]);wrows.extend(dict(witness=name,W=k[0],Q=k[1],direction_exact=str(x[k])) for k in U)
            for amp in ([F(1,10**6)] if a.smoke else [F(1,10**8),F(1,10**6)]):
                for sign in (-1,1):
                    ep={**E,**{k:E[k]+sign*amp*x[k] for k in U}}
                    for key,(cell,_) in cases.items():
                        old=roots[key];rec=dict(witness=name,amplitude=float(amp),sign=sign,W_lo=key[0],W_hi=key[1],q_stride=key[2],method=key[3]);
                        try:
                            new=exact_case(*key,cell,ep,'raw');sh=[new['root']-old['root']]+[u-v for u,v in zip(new['pair'],old['pair'])]+[u-v for u,v in zip(new['projected'],old['projected'])];rec.update(valid=True,all_nine_roots_exact=not any(sh),beta_change_exact=str(new['beta']-old['beta']))
                        except (ValueError,ZeroDivisionError) as exc:rec.update(valid=False,reason=str(exc),all_nine_roots_exact=False)
                        replays.append(rec)
                    for (alpha,h),ev0 in anchor_evs.items():
                        sc=(scales[0],scales[1],scales[2]/alpha);g=geos[h];ev=fields(g,sc,vec,sign*float(amp));bn=np.unique(g['bd'][:,1:]);nd=float(np.max(abs(ev['node_normal'][bn]-ev0['node_normal'][bn])));assert h!=1 or nd<1e-14
                        boundaries.append(dict(alpha=float(alpha),normal_stencil=h,witness=name,amplitude=float(amp),sign=sign,boundary_normal_max=nd))
                        # Replay selected radius configurations: h1/r1 and h2/r2, at anchors, not every homotopy step.
                        d=h
                        for field in FIELDS:
                            key=alpha,h,d,field
                            if key not in anchors:continue
                            A,ta=anchors[key];tb=tag(alpha,h,d,field,'replay',None,name,float(amp),sign);B=extract(g,ev,sc,h,d,field,tb,archive=False);compare(A,B,sc,ta,tb,'perturbation')
                    print('REPLAY',name,float(amp),sign,flush=True)
    records=dict(ridge_summary=summaries,nominal_segments=segments,nominal_tracks=tracks,persistence_summary=comparisons,matched_segments=matched,density_cells=density_rows,density_summary=density_summary,log_gradient_attribution=attribution,root_replay=replays,boundary_replay=boundaries,exact_witnesses=wrows)
    for name,rr in records.items():
        if rr:pd.DataFrame(rr).to_csv(out/(name+'.csv'),index=False)
    limits=['Alpha scales graph height; not a physical time or proof of a smooth population manifold.','Area is midpoint quadrature from averaged corner slopes; triangulated area is an independent quadrature control, not exact smooth area.','Omega/A is a cell-average density proxy, K is a discrete center approximation; agreement is not assumed.','Absolute values may be nonsmooth at zero; log tests require positive complete stencil.','Area-weight homotopy holds graph metric fixed; its endpoints are algebraically equivalent up to a constant chart area.','Adjacent nearest segment matches are proxies, not certified track identity, births or bifurcations; no topology certificate.','Resolution changes domain; h=2 boundary is not exactly locked by h=1 constraints.','No solver-admissibility or relocated equilibrium; Q not time.']
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',source_points_sha256=sha(raw),parent_manifests=man,parent_hashes_verified=counts,points=len(E),locked_exact_nullity=116,scope='smoke' if a.smoke else 'baseline' if a.baseline_only else 'full',alphas=[float(a) for a in alphas],resolutions=configs,root_replays=len(replays),valid_root_replays=sum(t['valid'] for t in replays),exact_root_replays=sum(t['all_nine_roots_exact'] for t in replays),limitations=limits)
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n')
    # Longest track per nominal or area-weight configuration, including endpoint orientation.
    longest={}
    for row in tracks:
        key=tuple(row[k] for k in ('alpha','normal_stencil','hessian_radius','field','stage','area_weight'))
        if key not in longest or row['segments']>longest[key]['segments']:longest[key]=row
    summary=dict(longest_tracks=list(longest.values()),scope=report['scope'],classification=report['classification'],density_summary=density_summary,log_gradient_attribution=attribution,ridge_summary=summaries,persistence=comparisons,root_replays=report['root_replays'],exact_root_replays=report['exact_root_replays'],source_tables=[name+'.csv' for name,rr in records.items() if rr],limitations=limits)
    (out/'scientific_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (out/'csv_dictionary.json').write_bytes((Path(__file__).resolve().parent.parent/'csv_dictionary.json').read_bytes())
    lines=['# Population Geometry v35 — scientific results','',f"Scope: {report['scope']}. Classification: {report['classification']}.",'','## Density comparison','', '| Alpha | h | Cells | Median relative density–K difference | Median area ratio |','|---:|---:|---:|---:|---:|']
    for x in density_summary:lines.append('| {alpha} | {normal_stencil} | {cells} | {median_relative_density_K} | {median_area_ratio} |'.format(**x))
    lines+=['','## Ridge persistence (aggregate counts, repeated comparisons)','', '| Comparison | Matched / A / B |','|---|---|']
    for kind in sorted(set(x['comparison'] for x in comparisons)):
        rr=[x for x in comparisons if x['comparison']==kind];lines.append(f"| {kind} | {sum(x['matched'] for x in rr)} / {sum(x['segments_a'] for x in rr)} / {sum(x['segments_b'] for x in rr)} |")
    lines+=['','## Fixed-metric area weighting','', '| Alpha | h | r | Weight t | Segments | Tracks | Longest |','|---:|---:|---:|---:|---:|---:|---:|']
    for x in summaries:
        if x['stage']=='area_homotopy':lines.append('| {alpha} | {normal_stencil} | {hessian_radius} | {area_weight} | {segments} | {tracks} | {longest} |'.format(**x))
    lines+=['','## Exact root replays',f"{report['exact_root_replays']} / {report['root_replays']}",'','## Interpretation limits']+['- '+v for v in limits]
    (out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(lines)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
