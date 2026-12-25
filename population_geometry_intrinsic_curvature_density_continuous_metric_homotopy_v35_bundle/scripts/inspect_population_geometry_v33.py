#!/usr/bin/env python3
"""Track directional curvature crests and fixed-level contours on authenticated v32 geometry.
No missing-cell bridges, no temporal interpretation, no solver-admissibility claim.
"""
import argparse, io, json, sys
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as F
import numpy as np
import pandas as pd
from parent_reference import authenticated, sha
from energy_reference_v27 import source, exact_case
from inspect_population_geometry_v29 import operators, echelon, dot, matrix, exact_kernel
from inspect_population_geometry_v30 import root_constraints, null_basis, stencil, SCALES
from inspect_population_geometry_v31 import corners, grid, quad, curvature, unit, move, angle
from inspect_population_geometry_v32 import topology


def stencil_h(k,h):
    w,q=k; a=F(1,2*h)
    return ({(w,q+h):a,(w,q-h):-a},{(w+h,q):a,(w-h,q):-a})


def geometry(E,h,U):
    # Require intermediate neighbors too; no wider stencil may bridge a hole.
    nodes=sorted(k for k in E if all(j in E for t in range(1,h+1) for r in stencil_h(k,t) for j in r))
    ni={k:i for i,k in enumerate(nodes)}; cells=[k for k in nodes if all(j in ni for j in corners(*k))]
    ci=np.array([[ni[j] for j in corners(*k)] for k in cells],int); comp,bd=topology(ci)
    slopes=np.array([[float(dot(r,E)) for r in stencil_h(k,h)] for k in nodes]); US=set(U)
    active=np.array([i for i,k in enumerate(nodes) if any(j in US for r in stencil_h(k,h) for j in r)],int)
    J=np.stack([matrix([stencil_h(nodes[i],h)[j] for i in active],U) for j in (0,1)],axis=1)
    en=np.array([float(E[k]) for k in nodes]); ei={k:i for i,k in enumerate(cells)}
    return dict(h=h,nodes=nodes,cells=cells,ci=ci,comp=comp,bd=bd,slopes=slopes,active=active,J=J,en=en,ei=ei)


def evaluate(g,sc,x=None,amp=0):
    sw,sq,se=sc; sl=g['slopes'].copy(); en=g['en'].copy()
    if x is not None:
        sl[g['active']]+=amp*np.einsum('nij,j->ni',g['J'],x)
        en+=amp*g['energy_direction']@x
    v=np.column_stack((-sw/se*sl[:,1],-sq/se*sl[:,0],np.ones(len(sl))))
    n=unit(v); ci=g['ci']; z=quad(n[ci]); k,_,_=curvature(v,ci,sc)
    return {'abs_holonomy':abs(z),'abs_gaussian_proxy':abs(k),'signed_holonomy':z,'normal':unit(n[ci].mean(1)), 'height':en[ci].mean(1)/se,'node_normal':n}


def candidates(g,values,axis,kind='crest',level=None,prom=0.):
    # axis is longitudinal chart coordinate. Peaks are transverse, not Hessian height ridges.
    # A plateau is not a resolved maximum; linear contour crossings use half-open convention.
    t=1-axis; lookup=g['ei']; out=[]; scale=max(float(np.max(abs(values))),1e-300); tol=32*np.finfo(float).eps*scale
    for i,k in enumerate(g['cells']):
        def neigh(d):return lookup.get(tuple(k[j]+(d if j==t else 0) for j in (0,1)))
        r=neigh(1); l=neigh(-1); y=float(values[i]); off=0.; sense=0
        if r is None or g['comp'][r]!=g['comp'][i]:continue
        yr=float(values[r])
        if kind=='crest':
            if l is None or g['comp'][l]!=g['comp'][i]:continue
            yl=float(values[l]); p=min(y-yl,y-yr)
            if p<=max(tol,prom*max(abs(y),tol)):continue
            den=yl-2*y+yr; off=.5*(yl-yr)/den
            if abs(off)>.5000000001:continue
            y=y-.25*(yl-yr)*off; j=r if off>=0 else l; w=abs(off)
        else:
            if not ((y<=level<yr) or (yr<=level<y)):continue
            if abs(yr-y)<=tol:continue
            off=(level-y)/(yr-y); sense=1 if yr>y else -1; j=r; w=off; y=level; p=abs(yr-float(values[i]))
        out.append(dict(i=i,j=j,w=w,along=k[axis]+.5,across=k[t]+.5+off,component=int(g['comp'][i]),sense=sense,value=y,prominence=p,anchors=[k,g['cells'][r]]+([g['cells'][l]] if kind=='crest' else [])))
    return out


def connect(g,pts,axis,maxjump=2.):
    # Mutual nearest between adjacent slices, same component/sense, entire swept rectangle present.
    groups=defaultdict(list); lookup=g['ei']; t=1-axis
    for i,p in enumerate(pts):groups[p['along']].append(i)
    nxt={}; prv={}
    for a,ii in groups.items():
        jj=groups.get(a+1,[]); choices=defaultdict(list); rev=defaultdict(list)
        for i in ii:
            p=pts[i]
            for j in jj:
                q=pts[j]; d=abs(p['across']-q['across'])
                if d>maxjump or (p['component'],p['sense'])!=(q['component'],q['sense']):continue
                anchors=p['anchors']+q['anchors']; lo=min(k[t] for k in anchors); hi=max(k[t] for k in anchors)
                ok=True
                for aa in (int(a),int(a+1)):
                    for bb in range(lo,hi+1):
                        k=(aa,bb) if axis==0 else (bb,aa); m=lookup.get(k)
                        if m is None or g['comp'][m]!=p['component']:ok=False;break
                    if not ok:break
                if ok:choices[i].append((d,j));rev[j].append((d,i))
        for i,c in choices.items():
            c.sort(); d,j=c[0]; rr=sorted(rev[j]);
            if len(c)>1 and abs(c[1][0]-d)<1e-10:continue
            if len(rr)>1 and abs(rr[1][0]-rr[0][0])<1e-10:continue
            if rr[0][1]==i:nxt[i]=j;prv[j]=i
    tracks=[]
    for i in range(len(pts)):
        if i in prv:continue
        tr=[i]
        while tr[-1] in nxt:tr.append(nxt[tr[-1]])
        tracks.append(tr)
    assert sum(map(len,tracks))==len(pts)
    return tracks


def track_geometry(g,ev,pts,tr,axis,sc):
    sw,sq,se=sc; xyz=[]; norms=[]
    for i in tr:
        p=pts[i]; k=(p['along'],p['across']) if axis==0 else (p['across'],p['along']); w=p['w']; a,b=p['i'],p['j']; h=(1-w)*ev['height'][a]+w*ev['height'][b]; n=unit(((1-w)*ev['normal'][a]+w*ev['normal'][b])[None,:])[0]
        xyz.append([k[0]/sw,k[1]/sq,h]);norms.append(n)
    xyz=np.array(xyz);norms=np.array(norms); d=np.diff(xyz,axis=0); ang=[]; turns=[]
    if len(d):
        # Orientation from increasing Q toward increasing W; reverse each chord if Q decreases.
        for dw,dq,de in d:
            if dq<0:dw,dq=-dw,-dq
            ang.append(float(np.degrees(np.arctan2(dw,dq))) if dq!=0 else np.nan)
        # Incoming/outgoing projected tangent at same node; intrinsic signed turn in chosen graph metric.
        for j in range(1,len(xyz)-1):
            n=norms[j]; a=d[j-1]-n*np.dot(d[j-1],n); b=d[j]-n*np.dot(d[j],n)
            if np.linalg.norm(a)>0 and np.linalg.norm(b)>0:turns.append(float(np.arctan2(np.dot(n,np.cross(a,b)),np.dot(a,b))))
    # Compare projected path tangents after minimal normal transport to the next node.
    transported=[]
    if len(d):
        tangent=np.vstack((d[0],d[:-1]+d[1:],d[-1])); tangent-=norms*np.sum(tangent*norms,axis=1)[:,None]
        valid=np.linalg.norm(tangent,axis=1)>1e-15; ii=np.flatnonzero(valid[:-1]&valid[1:]);
        if len(ii):transported=angle(move(norms[ii],norms[ii+1],unit(tangent[ii])),unit(tangent[ii+1]),norms[ii+1]).tolist()
    return xyz,norms,ang,turns,transported


def catalogue(g,ev,sc,levels,detail=False):
    stats=[]; points=[]; allpts={}; trackrows=[]
    for field in ('abs_holonomy','abs_gaussian_proxy'):
        for axis in (0,1):
            for kind,level,prom,label in [('crest',None,0.,'crest'),('crest',None,1e-6,'crest_prom1e-6')]+[('contour',lv,0.,'level_'+str(i)) for i,lv in enumerate(levels[field])]:
                # During finite replay retain primary crest and all fixed levels; stricter peak control nominal only.
                if not detail and label=='crest_prom1e-6':continue
                pts=candidates(g,ev[field],axis,kind,level,prom); trs=connect(g,pts,axis); key=(field,axis,label);allpts[key]=pts
                eligible=[tr for tr in trs if len(tr)>=3]; angles=[]; turns=[]; transport=[]; rising=0; total=0
                for ti,tr in enumerate(trs):
                    xyz,n,ang,turn,roll=track_geometry(g,ev,pts,tr,axis,sc)
                    if len(tr)>=3:angles.extend(a for a in ang if np.isfinite(a));turns+=turn; transport+=roll; rising+=sum(a>0 for a in ang if np.isfinite(a));total+=sum(np.isfinite(a) for a in ang)
                    if detail:
                        trackrows.append(dict(field=field,axis=axis,feature=label,track=ti,nodes=len(tr),W_start=xyz[0,0]*sc[0],Q_start=xyz[0,1]*sc[1],W_end=xyz[-1,0]*sc[0],Q_end=xyz[-1,1]*sc[1],energy_height_change=xyz[-1,2]-xyz[0,2],median_angle_deg=float(np.nanmedian(ang)) if any(np.isfinite(ang)) else np.nan,absolute_turn_rad=sum(abs(t) for t in turn),signed_turn_rad=sum(turn),transport_abs_rad=sum(abs(t) for t in roll),transport_signed_rad=sum(roll)))
                        for j,i in enumerate(tr):points.append(dict(field=field,axis=axis,feature=label,track=ti,step=j,W=xyz[j,0]*sc[0],Q=xyz[j,1]*sc[1],height=xyz[j,2],value=pts[i]['value'],prominence=pts[i]['prominence'],component=pts[i]['component'],sense=pts[i]['sense'],normal_W=n[j,0],normal_Q=n[j,1],normal_E=n[j,2]))
                stats.append(dict(field=field,axis=axis,feature=label,level=level,candidates=len(pts),tracks=len(trs),tracks_ge3=len(eligible),longest=max(map(len,trs),default=0),points_in_tracks_ge3=sum(map(len,eligible)),resolved_angles=total,positive_angles=rising,median_angle_deg=float(np.median(angles)) if angles else np.nan,median_abs_turn_rad=float(np.median(abs(np.array(turns)))) if turns else np.nan,median_abs_transport_rad=float(np.median(abs(np.array(transport)))) if transport else np.nan))
    return stats,points,trackrows,allpts


def compare(g,old,new,window=None):
    # Same slice and component, mutual nearest within two transverse grid units. Birth/loss separate.
    rows=[]; matches=[]
    for key,pp in old.items():
        if key not in new:continue
        field,axis,label=key; qq=new[key]; aa=defaultdict(list); bb=defaultdict(list)
        def inside(p):
            q=p['along'] if axis==1 else p['across'];return window is None or window[0]<=q<=window[1]
        for i,p in enumerate(pp):
            if inside(p):aa[p['along'],p['component'],p['sense']].append(i)
        for j,p in enumerate(qq):
            if inside(p):bb[p['along'],p['component'],p['sense']].append(j)
        delta=[]; count_a=sum(map(len,aa.values()));count_b=sum(map(len,bb.values()))
        for group,ii in aa.items():
            jj=bb.get(group,[])
            if not jj:continue
            for i in ii:
                cand=sorted((abs(pp[i]['across']-qq[j]['across']),j) for j in jj); d,j=cand[0]
                rev=sorted((abs(pp[k]['across']-qq[j]['across']),k) for k in ii)
                if d>2 or rev[0][1]!=i or (len(cand)>1 and abs(cand[1][0]-d)<1e-10) or (len(rev)>1 and abs(rev[1][0]-rev[0][0])<1e-10):continue
                p,q=pp[i],qq[j]; t=1-axis; lo=min(k[t] for k in p['anchors']+q['anchors']); hi=max(k[t] for k in p['anchors']+q['anchors']); a=int(p['along']);
                if any(((a,b) if axis==0 else (b,a)) not in g['ei'] for b in range(lo,hi+1)):continue
                dd=q['across']-p['across'];delta.append(dd);matches.append(dict(field=field,axis=axis,feature=label,along=p['along'],across_nominal=p['across'],across_new=q['across'],delta=dd,component=p['component']))
        rows.append(dict(field=field,axis=axis,feature=label,nominal=count_a,perturbed=count_b,matched=len(delta),lost=count_a-len(delta),born=count_b-len(delta),max_abs_shift=max(map(abs,delta),default=np.nan),rms_shift=float(np.sqrt(np.mean(np.square(delta)))) if delta else np.nan,mean_signed_shift=float(np.mean(delta)) if delta else np.nan))
    return rows,matches


def selftest():
    # Synthetic field with known upward ridge; gap cannot be bridged.
    cells=[(w,q) for w in range(9) for q in range(8) if q!=4]; g=dict(cells=cells,ei={k:i for i,k in enumerate(cells)},comp=np.array([int(q>4) for w,q in cells]));y=np.array([10-(w-(2.13+.23*q))**2 for w,q in cells]); p=candidates(g,y,1);t=connect(g,p,1);assert sorted(map(len,t))==[3,4];assert max(abs(z['across']-(2.63+.23*(z['along']-.5))) for z in p)<1e-12
    assert not candidates(g,np.array([float(w) for w,q in cells]),1)
    z=candidates(g,np.array([float(w) for w,q in cells]),1,'contour',3.3);assert len(z)==7 and all(abs(p['across']-3.8)<1e-12 for p in z)
    print('SELF TEST PASS: shifted parabola, monotone no crest, fixed-level crossings, missing slice split',flush=True)


def main():
    p=argparse.ArgumentParser();
    for i in (1,28,29,30,31,32):p.add_argument('--parent-v'+str(i),default='population_geometry_v'+str(i))
    p.add_argument('--out-dir',default='population_geometry_v33');p.add_argument('--self-test',action='store_true');p.add_argument('--baseline-only',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir())
    keep={28:['separable_q_factors.csv','run_report.json'],29:['run_report.json'],30:['operators.npz','run_report.json'],31:['run_report.json'],32:['operators.npz','run_report.json','exact_witnesses.csv']};anchors={28:'separable_q_factors.csv',29:'energy_flag_transport.csv',30:'operators.npz',31:'witness_holonomy_summary.csv',32:'witness_flux_summary.csv'}
    d={};r={};man={};counts={}
    for i in keep:d[i],hh,man[i]=authenticated(getattr(a,'parent_v'+str(i)),anchors[i],keep[i]);r[i]=json.loads(d[i]['run_report.json']);counts[i]=len(hh)
    assert r[29]['parent_manifest']==man[28]
    for i in (30,31):
        for j in range(28,i):assert r[i]['parent_v'+str(j)+'_manifest']==man[j]
    assert all(r[32]['parent_manifests'][str(i)]==man[i] for i in range(28,32))
    raw=source(a.parent_v1,'points_all.csv.gz');assert all(t['source_points_sha256']==sha(raw) for t in r.values());df=pd.read_csv(io.BytesIO(raw),compression='gzip',usecols=['Winding','Numberline_Q','E','Type','geom_component','geom_branch','geom_status'],dtype={'E':str});df=df[df.Type.eq('Converged')&df.geom_component.eq(4)&df.geom_branch.eq(0)&df.geom_status.eq('eligible')];E={(int(t.Winding),int(t.Numberline_Q)):F(t.E) for t in df.itertuples()};assert len(E)==len(df)==15117
    factors=pd.read_csv(io.BytesIO(d[28][keep[28][0]]),dtype={'q_factor':str});cases,U,rows,profiles=operators(factors);L,roots=root_constraints(cases,profiles,E,U);US=set(U);op=np.load(io.BytesIO(d[32]['operators.npz']),allow_pickle=False);assert np.array_equal(op['coordinates'],U)
    g1=geometry(E,1,U);assert np.array_equal(op['cells'],g1['cells']) and np.array_equal(op['boundary'],g1['bd']);g2=geometry(E,2,U); geos=[g1,g2]
    G=[{j:t for j,t in rr.items() if j in US} for i in np.unique(g1['bd'][:,1:]) for rr in stencil(*g1['nodes'][i])];G=[rr for rr in G if rr];C=L+G;assert len(echelon(C))==156
    for g in geos:
        em=np.zeros((len(g['nodes']),len(U)));ix={k:i for i,k in enumerate(U)}
        for i,k in enumerate(g['nodes']):
            if k in ix:em[i,ix[k]]=1
        g['energy_direction']=em
    print('AUTHENTICATED',counts,'points',len(E),'cells',[len(g['cells']) for g in geos],'locked nullity',len(U)-len(echelon(C)),flush=True)
    def save(name,rec):pd.DataFrame(rec).to_csv(out/(name+'.csv'),index=False)
    baselines={}; stats=[]; tracks=[]; pts=[]; comparisons=[]; levrows=[]; scales=r[29]['energy_graph_scales']; common=set(g2['cells'])&set(g1['cells'])
    for f in SCALES:
        sc=(scales[0],scales[1],scales[2]*f);ev1=evaluate(g1,sc);ids=[g1['ei'][k] for k in sorted(common)]; levels={field:np.quantile(ev1[field][ids],[.25,.5,.75]).tolist() for field in ('abs_holonomy','abs_gaussian_proxy')}
        for field,ll in levels.items():
            for i,lv in enumerate(ll):levrows.append(dict(scale=f,field=field,level_id=i,value=lv,common_cells=len(common)))
        for g in geos:
            h=g['h'];ev=ev1 if h==1 else evaluate(g,sc);s,pnt,tr,cat=catalogue(g,ev,sc,levels,True);baselines[f,h]=(ev,cat,levels,sc)
            for target,rr in [(stats,s),(pts,pnt),(tracks,tr)]:target.extend(dict(scale=f,stencil=h,**row) for row in rr)
            print('BASELINE',f,h,'crests',[(x['field'],x['axis'],x['candidates'],x['longest']) for x in s if x['feature']=='crest'],flush=True)
        # Compare point locations only within common cell support, excluding missing stencil neighborhoods.
        def restrict(cat,g):
            return {key:[dict(p,component=int(g1['comp'][g1['ei'][g['cells'][p['i']]]])) for p in pp if all(k in common for k in p['anchors'])] for key,pp in cat.items()}
        rr,_=compare(dict(g1,ei={k:g1['ei'][k] for k in common}),restrict(baselines[f,1][1],g1),restrict(baselines[f,2][1],g2));comparisons.extend(dict(scale=f,**x) for x in rr)
    for name,rec in [('nominal_summary',stats),('nominal_points',pts),('nominal_tracks',tracks),('stencil_comparison',comparisons),('fixed_levels',levrows)]:save(name,rec)
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',source_points_sha256=sha(raw),parent_manifests=man,parent_hashes_verified=counts,points=len(E),cells_h1=len(g1['cells']),cells_h2=len(g2['cells']),common_cells=len(common),locked_exact_nullity=116,baseline_only=a.baseline_only,smoke=a.smoke,limitations=['Directional transverse maxima, not coordinate-invariant Hessian ridges. Contours are separate observables.','Continuation uses mutual nearest adjacent-slice matching with a two-grid-unit gate; ambiguity breaks tracks.','Coordinates normalized as v29; Q is not time; W discrete.','Wider stencil has different domain and does not inherit exact boundary locking.','Localized support controls remain within inherited coordinates; no relocated equilibrium or solver-admissible perturbations.','Finite shifts use interpolated maxima/crossings; births/losses depend on threshold and matching.'])
    if not a.baseline_only:
        wt=pd.read_csv(io.BytesIO(d[32]['exact_witnesses.csv']),dtype={'direction_exact':str});witnesses={}
        for name,gg in wt.groupby('witness'):
            if name.startswith('root_boundary_locked__'):witnesses[name]={ (int(t.W),int(t.Q)):F(t.direction_exact) for t in gg.itertuples()}
        assert len(witnesses)==2; spaces=[]
        # Exact left/right support controls, not artificially translated perturbations.
        for name,allowed in [('left_support',lambda k:k[1]<550),('right_support',lambda k:k[1]>550),('low_W_support',lambda k:k[0]<=11),('high_W_support',lambda k:k[0]>=13)]:
            CC=C+[{k:F(1)} for k in U if not allowed(k)];piv=echelon(CC);dim=len(U)-len(piv);spaces.append(dict(space=name,exact_nullity=dim))
            if dim:
                K,_,_=null_basis(CC,U,len(piv));_,_,vh=np.linalg.svd(op['H_1']@K,full_matrices=False);witnesses[name]=exact_kernel(K@vh[0],piv,U);assert all(dot(t,witnesses[name])==0 for t in CC)
        save('support_spaces',spaces)
        if a.smoke:witnesses={k:v for k,v in witnesses.items() if k.endswith('_strong')};assert len(witnesses)==1
        replay=[]; summaries=[]; changes=[]; shoulders=[]; flux=[]; wr=[]; finite_tracks=[]
        for name,x in witnesses.items():
            assert set(x)==US and all(dot(t,x)==0 for t in C);vec=np.array([float(x[k]) for k in U]);wr.extend(dict(witness=name,W=k[0],Q=k[1],direction_exact=str(x[k])) for k in U)
            for amp in ([F(1,10**6)] if a.smoke else [F(1,10**8),F(1,10**6)]):
                for sign in (-1,1):
                    ep={**E,**{k:E[k]+sign*amp*x[k] for k in U}}
                    for key,(cell,_) in cases.items():
                        old=roots[key];rec=dict(witness=name,amplitude=float(amp),sign=sign,W_lo=key[0],W_hi=key[1],q_stride=key[2],method=key[3]);
                        try:
                            new=exact_case(*key,cell,ep,'raw');sh=[new['root']-old['root']]+[u-v for u,v in zip(new['pair'],old['pair'])]+[u-v for u,v in zip(new['projected'],old['projected'])];rec.update(valid=True,all_nine_roots_exact=not any(sh),beta_change_exact=str(new['beta']-old['beta']))
                        except (ValueError,ZeroDivisionError) as exc:rec.update(valid=False,reason=str(exc),all_nine_roots_exact=False)
                        replay.append(rec)
                    for f in SCALES:
                        for g in geos:
                            h=g['h'];base,cat,levels,sc=baselines[f,h];ev=evaluate(g,sc,vec,sign*float(amp)); tag=dict(witness=name,amplitude=float(amp),sign=sign,scale=f,stencil=h);dz=ev['signed_holonomy']-base['signed_holonomy'];bdn=np.unique(g['bd'][:,1:]); nd=float(np.max(abs(ev['node_normal'][bdn]-base['node_normal'][bdn])));assert h!=1 or nd<1e-14;flux.append(dict(**tag,boundary_normal_max=nd,absolute_activity=float(abs(dz).sum()),signed_sum=float(dz.sum())))
                            # Feature continuation in full population; local reporting in fixed Q window.
                            st,_,_,newcat=catalogue(g,ev,sc,levels,False);finite_tracks.extend(dict(**tag,**row) for row in st);rr,mm=compare(g,cat,newcat,(520,580));summaries.extend(dict(**tag,**row) for row in rr);changes.extend(dict(**tag,**row) for row in mm if abs(row['delta'])>1e-12)
                            # Window/center control; separate activity of |delta| from nominal crests.
                            qs=np.array([k[1]+.5 for k in g['cells']]);
                            for center in (540,550,560):
                                for side,mask in [('left',(qs>=center-18)&(qs<center-3)),('center',abs(qs-center)<=3),('right',(qs>center+3)&(qs<=center+18))]:
                                    z=abs(dz[mask]);shoulders.append(dict(**tag,center=center,side=side,cells=len(z),activity=float(z.sum()),mean_activity=float(z.mean()) if len(z) else np.nan))
                print('REPLAY',name,float(amp),flush=True)
        for name,rec in [('exact_witnesses',wr),('root_replay',replay),('feature_response_summary',summaries),('feature_matched_shifts',changes),('shoulder_controls',shoulders),('boundary_replay',flux),('finite_track_summary',finite_tracks)]:save(name,rec)
        report.update(witnesses=len(witnesses),root_replays=len(replay),valid_root_replays=sum(t['valid'] for t in replay),exact_root_replays=sum(t['all_nine_roots_exact'] for t in replay))
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
