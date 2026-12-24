#!/usr/bin/env python3
"""Concentration locus and triangular profile emergence in a fixed numerical population."""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
KEY=['W_lo','W_hi','q_stride','method','root_id','segment']
EX=KEY+['i','j']

def area(x,y): return float(np.dot(np.diff(x),(y[:-1]+y[1:])/2))
def abs_area(x,y):
    a,b=y[:-1],y[1:]; d=np.diff(x); z=a*b<0
    v=(abs(a)+abs(b))/2
    v[z]=(a[z]**2+b[z]**2)/(2*(abs(a[z])+abs(b[z])))
    return float(d@v)
def distance(x,y,u,v):
    if area(x,y)<=0 or area(u,v)<=0:return np.nan
    k=np.unique(np.r_[x,u]);return .5*abs_area(k,np.interp(k,x,y)/area(x,y)-np.interp(k,u,v)/area(u,v))
def overlap(p):
    # Four folded signed-threshold intersections, independent of stored selectors.
    a,b,c,d=p.T; vals=[]
    for s,t in itertools.product([1,-1],repeat=2):
        lo=np.maximum(np.maximum(np.minimum(s*a,s*b),np.minimum(t*c,t*d)),0)
        hi=np.minimum(np.maximum(s*a,s*b),np.maximum(t*c,t*d))
        vals.append(np.maximum(hi-lo,0))
    return np.array(vals).T

def affine_knots(q,p):
    # Every possible switch lies at a zero of a primitive or a signed pair difference.
    a=p[:-1];d=np.diff(p,axis=0);cuts=[np.zeros(len(a)),np.ones(len(a))]
    for i in range(4):
        for j,s in [(None,0)]+[(j,s) for j in range(i+1,4) for s in [-1,1]]:
            v=a[:,i] if j is None else a[:,i]+s*a[:,j]; r=d[:,i] if j is None else d[:,i]+s*d[:,j]
            t=np.divide(-v,r,out=np.full(len(v),2.),where=r!=0);cuts.append(np.where((t>0)&(t<1),t,1.))
    qx=q[:-1,None]+np.diff(q)[:,None]*np.stack(cuts,axis=1)
    return np.unique(np.r_[qx.ravel(),q[-1]])
def interp(q,p,x):return np.column_stack([np.interp(x,q,p[:,j]) for j in range(4)])
def quantile(x,y,p):
    m=np.diff(x)*(y[:-1]+y[1:])/2;cum=np.r_[0,np.cumsum(m)]; target=p*cum[-1];i=min(len(m)-1,np.searchsorted(cum,target,side='right')-1);lo,hi=0.,1.
    for _ in range(50):
        t=(lo+hi)/2
        if cum[i]+(x[i+1]-x[i])*(y[i]*t+(y[i+1]-y[i])*t*t/2)<target:lo=t
        else:hi=t
    return float(x[i]+(x[i+1]-x[i])*(lo+hi)/2)
def tent(x):return 4*np.minimum(x,1-x)
def metrics(x,y):
    A=area(x,y);assert A>0
    q50=quantile(x,y,.5);im=int(np.argmax(y));mid=np.unique(np.r_[x,.5]);yy=np.interp(mid,x,y)
    # Exact first moment of an affine segment.
    dx=np.diff(x);cent=float(np.sum(dx*(x[:-1]*(2*y[:-1]+y[1:])+x[1:]*(y[:-1]+2*y[1:]))/6)/A)
    return dict(area=A,q50=q50,centroid=cent,peak_x=float(x[im]),peak=float(y[im]),triangle_distance=distance(x,y,np.array([0.,.5,1.]),np.array([0.,2.,0.])),iqr=quantile(x,y,.75)-quantile(x,y,.25))
def selftest():
    q=np.array([0.,1.]);p=np.array([[0.,2.,2.,4.],[2.,4.,0.,2.]])
    k=affine_knots(q,p);y=overlap(interp(q,p,k)).sum(1);assert np.allclose(k,[0,.5,1]) and np.allclose(y,[0,2,0]);assert distance(k,y,k,tent(k))<1e-14
    x=np.array([0.,.25,1.]);y=np.array([0.,1.,0.]);assert abs(metrics(x,y)['centroid']-1.25/3)<1e-14
    assert abs(abs_area(np.array([0.,1.]),np.array([-1.,1.]))-.5)<1e-14
    print('SELF TEST PASS: affine threshold intersections, triangular profile, exact absolute integral, first moment',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent-v8');ap.add_argument('--parent-v13');ap.add_argument('--parent-v14');ap.add_argument('--out-dir',default='population_geometry_v15');ap.add_argument('--self-test',action='store_true');a=ap.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()),'Output must be empty'
    b8,h8,m8=authenticated(a.parent_v8,'pair_fields.csv.gz',['pair_fields.csv.gz','root_replay.csv','run_report.json'])
    b13,h13,m13=authenticated(a.parent_v13,'active_subcells.csv.gz',['active_subcells.csv.gz','lobe_asymmetry.csv','run_report.json'])
    b14,h14,m14=authenticated(a.parent_v14,'profile_moments.csv',['profile_moments.csv','matched_stencil_moments.csv','kappa_postselection.csv','run_report.json'])
    assert json.loads(b13['run_report.json'])['v8_manifest_sha256']==m8 and json.loads(b14['run_report.json'])['v13_manifest_sha256']==m13
    pa=csv(b8['pair_fields.csv.gz'],True);roots=csv(b8['root_replay.csv']);cells=csv(b13['active_subcells.csv.gz'],True);lob=csv(b13['lobe_asymmetry.csv']);df=csv(b14['profile_moments.csv']);matched=csv(b14['matched_stencil_moments.csv']);assert len(df)==int(lob.valid_moment.sum()) and df.lobe_id.is_unique and not roots.duplicated(KEY).any()
    pg=pa.groupby(KEY,sort=False);cg=cells.groupby(EX,sort=False);rg=roots.set_index(KEY).Q_root.to_dict();rows=[];profiles=[];cache={};err={}
    def ck(k,v):err[k]=max(err.get(k,0.),float(abs(v)))
    for r in df.itertuples(index=False):
        key=tuple(getattr(r,k) for k in KEY);ex=key+(r.i,r.j);A,B=r.Q_open,r.Q_close;W=B-A
        if key not in cache:
            z=pg.get_group(key).sort_values(['Q','radius']);n=int(r.width)//2;q=z.Q.to_numpy().reshape(-1,n)[:,0];assert np.all(np.diff(q)==1);cache[key]=(q,z.L.to_numpy().reshape(-1,n),z.R.to_numpy().reshape(-1,n))
        q,L,R=cache[key];p=np.column_stack([L[:,r.i-1],L[:,r.j-1],R[:,r.i-1],R[:,r.j-1]])
        assert q[0]<=A<B<=q[-1];base=np.r_[A,q[(q>A)&(q<B)],B];v=interp(q,p,base);k=affine_knots(base,v);x=(k-A)/W;y=overlap(interp(base,v,k)).sum(1)
        # Cross-check the independent primitive reconstruction against every parent affine subcell, including midpoints.
        c=cg.get_group(ex);c=c[(c.Q_left>=A)&(c.Q_right<=B)].sort_values('Q_left');assert len(c)>0 and c.Q_left.iloc[0]==A and c.Q_right.iloc[-1]==B
        xl=(c.Q_left.to_numpy()-A)/W;xr=(c.Q_right.to_numpy()-A)/W;pm=c.overlap_mid.to_numpy();ps=c.slope.to_numpy();d=c.Q_right.to_numpy()-c.Q_left.to_numpy();oldx=np.r_[xl,xr[-1]];oldy=np.r_[pm-ps*d/2,(pm+ps*d/2)[-1]];scale=max(y.max(),1e-30)
        u=np.unique(np.r_[x,oldx,(xl+xr)/2]);e=float(np.max(abs(np.interp(u,x,y)-np.interp(u,oldx,oldy))));ck('primitive_profile_abs',e);ck('primitive_profile_rel',e/scale);assert e/scale<1e-8
        ck('endpoint_rel',max(abs(y[0]),abs(y[-1]))/scale);assert max(abs(y[0]),abs(y[-1]))/scale<1e-8;y[0]=y[-1]=0
        m=metrics(x,y);ck('v14_q50',m['q50']-r.mass_q50);ck('v14_centroid',m['centroid']-r.centroid_x);ck('v14_iqr',m['iqr']-r.mass_iqr);ck('v14_area_rel',m['area']/r.area_normalized-1)
        # Endpoint secants are fixed by the four primitives, not fitted to overlap.
        sec=v[[0,-1]];sx=affine_knots(np.array([0.,1.]),sec);sy=overlap(interp(np.array([0.,1.]),sec,sx)).sum(1);sy[0]=sy[-1]=0
        sp=interp(np.array([0.,1.]),sec,(base-A)/W);primitive_def=float(np.max(abs(v-sp))/scale);secarea=area(sx,sy);sm=metrics(sx,sy) if secarea>0 else None
        # Compare the symmetric tent to the tent with the same observed peak location (descriptive, not predictive).
        pk=m['peak_x'];peak_tent=distance(x,y,np.array([0.,pk,1.]),np.array([0.,2.,0.])) if 0<pk<1 else np.nan
        # Slope-jump concentration from authenticated active subcells (avoid near-coincident cut roundoff).
        jump=np.diff(ps)*W;loc=xr[:-1];act=np.sum(abs(jump));negative=np.sum(np.maximum(-jump,0));positive=np.sum(np.maximum(jump,0))
        Qroot=rg.get(key,np.nan);inside=bool(A<Qroot<B);q50=A+W*m['q50'];row={k:getattr(r,k) for k in EX+['center','width','lobe_id','Q_open','Q_close','width_Q']}
        row.update(Q_root=Qroot,root_inside=inside,Q50=q50,Qcentroid=A+W*m['centroid'],Qpeak=A+W*m['peak_x'],Qmid=(A+B)/2,offset_Q=q50-Qroot,offset_normalized=(q50-Qroot)/W,triangle_distance=m['triangle_distance'],peak_matched_triangle_distance=peak_tent,secant_area_ratio=secarea/m['area'],secant_triangle_distance=sm['triangle_distance'] if sm else np.nan,secant_profile_distance=distance(x,y,sx,sy),secant_Q50=A+W*sm['q50'] if sm else np.nan,primitive_secant_max_over_peak=primitive_def,secant_shape_valid=sm is not None,secant_knots=len(sx),jump_activity=act,jump_positive_fraction=positive/act if act else np.nan,jump_central_10pct_fraction=np.sum(abs(jump)[abs(loc-.5)<=.05])/act if act else np.nan,jump_central_20pct_fraction=np.sum(abs(jump)[abs(loc-.5)<=.1])/act if act else np.nan,jump_negative_centroid=float(loc@np.maximum(-jump,0)/negative) if negative else np.nan,area_Q=m['area']*W,profile_defect=r.profile_defect,mass_iqr=m['iqr'],root_segment_present=key in rg)
        rows.append(row)
        # Compact presentation profiles; exact integrals above use all reconstructed knots.
        xx=np.linspace(0,1,101);profiles.extend(dict(lobe_id=r.lobe_id,x=t,observed=o,secant=s,triangle=tr) for t,o,s,tr in zip(xx,np.interp(xx,x,y)/m['area'],np.interp(xx,sx,sy)/secarea if secarea>0 else np.full(len(xx),np.nan),tent(xx)))
    assert max(err[k] for k in ['v14_q50','v14_centroid','v14_iqr','v14_area_rel'])<1e-8
    f=pd.DataFrame(rows);f.to_csv(out/'lobe_triangle_geometry.csv',index=False);pr=pd.DataFrame(profiles);pr.to_csv(out/'normalized_profiles.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':1})
    groups={k:g for k,g in f.groupby(KEY,sort=False)};rr=[]
    for r in roots.itertuples(index=False):
        key=tuple(getattr(r,k) for k in KEY);allg=groups.get(key,f.iloc[:0]);g=allg[allg.root_inside];n=int(r.width)//2;expected=n*(n-1)//2;assert not g.duplicated(['i','j']).any(); d={k:getattr(r,k) for k in KEY+['center','width','Q_root','G_sign']};d.update(expected_pairs=expected,all_closed_lobes_same_segment=len(allg),containing_lobes=len(g),complete_pair_coverage=len(g)==expected,all_same_segment_Q50_span=allg.Q50.max()-allg.Q50.min(),Q50_span=g.Q50.max()-g.Q50.min(),Q50_median=g.Q50.median(),Q50_min=g.Q50.min(),Q50_max=g.Q50.max(),median_abs_offset_Q=g.offset_Q.abs().median(),max_abs_offset_Q=g.offset_Q.abs().max(),median_abs_normalized_offset=g.offset_normalized.abs().median(),lobe_width_median=g.width_Q.median(),lobe_width_ratio=g.width_Q.max()/g.width_Q.min() if len(g) else np.nan,median_triangle_distance=g.triangle_distance.median(),median_secant_distance=g.secant_profile_distance.median(),root_in_Q50_hull=bool(len(g) and g.Q50.min()<=r.Q_root<=g.Q50.max()))
        rr.append(d)
    R=pd.DataFrame(rr);R.to_csv(out/'root_concentration_locus.csv',index=False)
    # Same set of lobe identities across all eight stencils, inherited matching criterion.
    ix=f.set_index('lobe_id');ms=[]
    for r in matched.itertuples(index=False):
        ids=[int(x) for x in r.lobe_ids.split(';')];g=ix.loc[ids];d={k:getattr(r,k) for k in ['W_lo','W_hi','i','j','ordinal','lobe_ids']};d.update(center=(r.W_lo+r.W_hi)/2,all_root_inside=bool(g.root_inside.all()))
        for k in ['Q50','triangle_distance','secant_profile_distance','offset_Q','mass_iqr','jump_central_20pct_fraction']:
            d[k+'_min']=g[k].min();d[k+'_max']=g[k].max();d[k+'_range']=g[k].max()-g[k].min()
        ms.append(d)
    pd.DataFrame(ms).to_csv(out/'matched_lobe_persistence.csv',index=False)
    centers=[]
    for c,g in f.groupby('center'):
        h=g[g.root_inside];r=R[(R.center==c)&R.complete_pair_coverage&(R.expected_pairs>1)]
        centers.append(dict(center=c,lobes=len(g),root_containing_lobes=len(h),complete_multi_pair_windows=len(r),all_Q50_median=g.Q50.median(),root_containing_Q50_median=h.Q50.median(),all_triangle_median=g.triangle_distance.median(),containing_triangle_median=h.triangle_distance.median(),all_secant_median=g.secant_profile_distance.median(),containing_abs_offset_median=h.offset_Q.abs().median(),complete_multi_pair_span_median=r.Q50_span.median()))
    C=pd.DataFrame(centers);C.to_csv(out/'center_summary.csv',index=False)
    # Descriptive fits on medians; retain all centers and residuals. Fixed range from v14 exploratory observation.
    fit=C[C.center>=10];coef=np.polyfit(fit.center,fit.all_Q50_median,1);Cfit=fit[['center','all_Q50_median','root_containing_Q50_median']].copy();Cfit['prediction']=np.polyval(coef,fit.center);Cfit['residual']=Cfit.all_Q50_median-Cfit.prediction;Cfit.to_csv(out/'locus_fit.csv',index=False)
    (out/'kappa_postselection.csv').write_bytes(b14['kappa_postselection.csv'])
    # Standalone interactive HTML with every lobe and three normalized profiles.
    packed={str(int(k)):g[['x','observed','secant','triangle']].replace({np.nan:None}).to_numpy().tolist() for k,g in pr.groupby('lobe_id')};opts=''.join(f'<option value="{r.lobe_id}">W{r.W_lo}–W{r.W_hi}, h={r.q_stride}, {r.method}, {r.i}–{r.j}, Q={r.Q_open:.3f}–{r.Q_close:.3f}</option>' for r in f.itertuples());html='''<!doctype html><meta charset="utf-8"><title>v15 concentration geometry</title><style>body{font:16px system-ui;max-width:980px;margin:32px auto;padding:10px}canvas{width:100%;border:1px solid #ccc}select{max-width:100%}</style><h1>Population Geometry v15 — concentration and triangular emergence</h1><p>Blue: reconstructed overlap; orange: primitive endpoint-secant overlap; green: symmetric unit-area tent. Display samples only; CSV distances integrated on exact affine knots.</p><select id="sel">'''+opts+'''</select><canvas id="cv" width="920" height="460"></canvas><script>const data='''+json.dumps(packed,separators=(',',':'),allow_nan=False)+''';function draw(){const a=data[sel.value],c=cv.getContext('2d'),m=Math.max(...a.flatMap(v=>v.slice(1).filter(x=>x!==null)));c.clearRect(0,0,920,460);c.strokeStyle='#bbb';c.beginPath();c.moveTo(40,420);c.lineTo(890,420);c.moveTo(465,20);c.lineTo(465,420);c.stroke();for(const [i,col] of [[1,'#3478ad'],[2,'#d97732'],[3,'#299a7a']]){c.strokeStyle=col;c.lineWidth=2;c.beginPath();let started=false;for(const v of a){if(v[i]===null)continue;const x=40+850*v[0],y=420-380*v[i]/m;started?c.lineTo(x,y):c.moveTo(x,y);started=true}c.stroke()}}sel.onchange=draw;draw()</script>''';(out/'concentration_triangle_geometry.html').write_text(html,encoding='utf-8')
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v8_manifest_sha256=m8,v13_manifest_sha256=m13,v14_manifest_sha256=m14,hashes_verified={'v8':len(h8),'v13':len(h13),'v14':len(h14)},lobes=len(f),root_rows=len(R),root_containing_lobes=int(f.root_inside.sum()),same_root_segment_lobes=int(f.root_segment_present.sum()),complete_pair_coverage_roots=int(R.complete_pair_coverage.sum()),complete_multi_pair_roots=int((R.complete_pair_coverage&(R.expected_pairs>1)).sum()),secant_valid=int(f.secant_shape_valid.sum()),matched_lobe_families=len(ms),max_replay_errors=err,descriptive_locus_fit={'slope':float(coef[0]),'intercept':float(coef[1]),'max_abs_residual':float(Cfit.residual.abs().max())},python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Inherited nominal primitive affine interpolants, no new solver data or physical density','Endpoint-secant surrogate uses observed lobe boundaries; diagnostic, not independent prediction','Distances exact for reconstructed affine profiles; 101-point HTML is presentation only','Root-containing lobes selected by containment; report all same-segment lobes and coverage separately','Overlapping windows and stencils correlated; descriptive center medians not independent samples','No extrapolation; no kappa used for selection or fit; postselection copied unchanged'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'));print(json.dumps(report,indent=2));print(C.to_string(index=False),flush=True)
if __name__=='__main__':main()
