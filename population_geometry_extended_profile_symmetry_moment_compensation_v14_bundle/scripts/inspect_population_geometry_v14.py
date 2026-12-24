#!/usr/bin/env python3
"""Extended profile geometry, exact affine integrals and odd-profile jump attribution."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated, csv

KEY=['W_lo','W_hi','q_stride','method','root_id','segment','i','j']
FAM=['W_lo','W_hi','i','j']
CHANNELS=['handover','channel','primitive']
NODES,WEIGHTS=np.polynomial.legendre.leggauss(4)

def integrate(x,y):
    return float(np.sum(np.diff(x)*(y[:-1]+y[1:])/2))

def quadrature(x,y,k):
    d=np.diff(x); t=(NODES+1)/2
    xx=x[:-1,None]+d[:,None]*t; yy=y[:-1,None]+np.diff(y)[:,None]*t
    return float(np.sum(d[:,None]*WEIGHTS[None,:]/2*yy*(2*xx-1)**k))

def refined(x,y):
    z=(y[:-1]*y[1:]<0)
    t=x[:-1][z]-y[:-1][z]*np.diff(x)[z]/np.diff(y)[z]
    return np.unique(np.r_[x,t])

def mass_quantile(x,y,p):
    d=np.diff(x); m=d*(y[:-1]+y[1:])/2; cum=np.r_[0,np.cumsum(m)]; target=p*cum[-1]
    k=min(len(d)-1,int(np.searchsorted(cum,target,side='right')-1)); lo,hi=0.,1.
    for _ in range(50):
        t=(lo+hi)/2
        if cum[k]+d[k]*(y[k]*t+(y[k+1]-y[k])*t*t/2)<target:lo=t
        else:hi=t
    return float(x[k]+d[k]*(lo+hi)/2)

def jump_profile(x,t,j):
    # Dirichlet Green reconstruction of the continuous affine profile from slope jumps.
    idx=np.searchsorted(t,x,side='right'); cs=np.r_[0,np.cumsum(j)]; ct=np.r_[0,np.cumsum(j*t)]
    return x*cs[idx]-ct[idx]-x*np.sum(j*(1-t))

def measure(x,y,t,j):
    area=integrate(x,y); assert area>0
    peak=float(np.max(y)); im=int(np.argmax(y)); dx=np.diff(x)
    power=float(np.sum(dx*(y[:-1]**2+y[:-1]*y[1:]+y[1:]**2)/3))
    u=np.unique(np.r_[x,1-x,0,.25,.5,.75,1]); diff=np.interp(u,x,y)-np.interp(1-u,x,y)
    u=refined(u,diff); diff=np.interp(u,x,y)-np.interp(1-u,x,y)
    odd_abs=integrate(u,np.abs(diff))/2
    midpoint=(u[1:]+u[:-1])/2; signs=np.sign(np.interp(midpoint,u,diff))
    profile_components=[]; proj=[]; channel_l1=[]
    for jj in j.T:
        h=jump_profile(u,t,jj); hmirror=jump_profile(1-u,t,jj); odd=(h-hmirror)/2
        profile_components.append(odd)
        proj.append(float(np.sum(np.diff(u)*signs*(odd[1:]+odd[:-1])/2))/area)
        uu=refined(u,odd); channel_l1.append(integrate(uu,np.abs(np.interp(uu,u,odd)))/area)
    odd_replay=float(np.max(np.abs(np.sum(profile_components,axis=0)-diff/2)))
    qm=[mass_quantile(x,y,p) for p in [.25,.5,.75]]
    yl=np.interp(.5,x,y); xx=np.unique(np.r_[x,.25,.5,.75]); yy=np.interp(xx,x,y)
    central=(xx>=.25)&(xx<=.75); left=xx<=.5
    row=dict(area_normalized=area,peak=peak,peak_x=float(x[im]),peak_x_last=float(x[np.where(y==peak)[0][-1]]),centroid_x=(1+quadrature(x,y,1)/area)/2,mass_q25=qm[0],mass_q50=qm[1],mass_q75=qm[2],mass_iqr=qm[2]-qm[0],effective_width=area*area/power,central_half_mass=integrate(xx[central],yy[central])/area,left_half_mass=integrate(xx[left],yy[left])/area,profile_defect=odd_abs/area,odd_l1_activity=sum(channel_l1),odd_l1_cancellation=1-(odd_abs/area)/sum(channel_l1) if sum(channel_l1)>0 else np.nan,odd_profile_replay=odd_replay,odd_projection_residual=sum(proj)-odd_abs/area)
    for k in [1,3,5]:
        m=quadrature(x,y,k)/area; ker=((2*t-1)**(k+2)-(2*t-1))/(4*(k+1)*(k+2)); co=ker@j/area
        row[f'moment_{k}']=m; row[f'moment_{k}_residual']=float(m-co.sum())
        for name,v in zip(CHANNELS,co):row[f'moment_{k}_{name}']=float(v)
    for name,p,l in zip(CHANNELS,proj,channel_l1):row[f'odd_projection_{name}']=p;row[f'odd_l1_{name}']=l
    for label,mask in [('inner', (u>=.25)&(u<=.75)),('outer_left',u<=.25),('outer_right',u>=.75)]:
        row['odd_mass_'+label]=integrate(u[mask],np.abs(diff[mask]))/(2*odd_abs) if odd_abs>0 else np.nan
    return row

def selftest():
    for t0 in [.5,.25,.75]:
        x=np.array([0,t0,1.]); y=np.array([0,1.,0.]); j=np.array([[-1/t0-1/(1-t0),0,0]])
        r=measure(x,y,x[1:-1],j)
        assert abs(r['centroid_x']-(1+t0)/3)<1e-13
        assert abs(r['effective_width']-.75)<1e-13
        assert abs(r['moment_1_residual'])<1e-13 and abs(r['odd_projection_residual'])<1e-13
        assert abs(r['odd_profile_replay'])<1e-13
        if t0==.5:assert r['profile_defect']<1e-13
    print('SELF TEST PASS: symmetric/asymmetric triangles, exact moments, reflected profile, Green split')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent-v13');ap.add_argument('--out-dir');ap.add_argument('--self-test',action='store_true'); a=ap.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    names=['lobe_asymmetry.csv','active_subcells.csv.gz','endpoint_handovers.csv','kappa_postselection.csv','run_report.json','segment_summary.csv']
    data, hashes, manifest=authenticated(a.parent_v13,'lobe_asymmetry.csv',names)
    lob=csv(data[names[0]]); cells=csv(data[names[1]],True); events=csv(data[names[2]]); parent=json.loads(data[names[4]])
    assert len(cells)==csv(data[names[5]]).active_subcells.sum() and len(lob)==parent['lobes']
    cells=cells[cells[['active_pp','active_pn','active_np','active_nn']].any(axis=1)]
    cg=cells.groupby(KEY,sort=False); eg=events.groupby(KEY,sort=False)
    rows=[]; profiles=[]; err={}; valid=lob[lob.valid_moment]
    assert len(valid)==parent['valid_closed_lobes']
    for lid,r in valid.iterrows():
        key=tuple(r[k] for k in KEY); A,B=r.Q_open,r.Q_close; W=B-A
        c=cg.get_group(key); c=c[(c.Q_left>=A)&(c.Q_right<=B)].sort_values('Q_left'); assert len(c)>0
        l=c.Q_left.to_numpy(); h=c.Q_right.to_numpy(); s=c.slope.to_numpy(); mid=c.overlap_mid.to_numpy()
        yl=mid-s*(h-l)/2; yr=mid+s*(h-l)/2
        assert l[0]==A and h[-1]==B and np.all(l[1:]==h[:-1])
        x=(np.r_[l,h[-1]]-A)/W; y=np.r_[yl,yr[-1]]
        continuity=float(np.max(np.abs(yl[1:]-yr[:-1]),initial=0)); end=float(max(abs(y[0]),abs(y[-1])))
        # Enforce the parent closed contact convention only after checking residuals.
        scale=max(float(np.max(y)),1e-30); assert max(continuity,end)/scale<1e-8
        y[0]=y[-1]=0.; assert np.min(y)>=-scale*1e-10; y=np.maximum(y,0)
        e=eg.get_group(key) if key in eg.groups else events.iloc[:0]; e=e[(e.Q_event>A)&(e.Q_event<B)].sort_values('Q_event')
        assert e.Q_event.is_unique and np.isin(e.Q_event.to_numpy(),l[1:]).all()
        t=(l[1:]-A)/W; j=e.set_index('Q_event')[[k+'_jump' for k in CHANNELS]].reindex(l[1:],fill_value=0).to_numpy()*W
        assert np.max(np.abs(j.sum(axis=1)-np.diff(s)*W),initial=0)/scale<1e-8
        rr=measure(x,y,t,j); recon=jump_profile(x,t,j.sum(axis=1)); green=float(np.max(np.abs(recon-y)))
        assert green/scale<1e-8 and rr['odd_profile_replay']/scale<1e-8
        assert max(abs(rr[f'moment_{k}_residual']) for k in [1,3,5])<1e-8 and abs(rr['odd_projection_residual'])<1e-8
        rdict={k:r[k] for k in KEY+['center','width','Q_open','Q_close','width_Q','handovers','channel_changes','opening_slope','closing_slope','moment_handover','moment_channel','moment_primitive']}
        rdict.update(lobe_id=int(lid),edge_defect=abs(r.closing_slope-r.opening_slope)/(r.closing_slope+r.opening_slope),area_Q=rr['area_normalized']*W,continuity_error=continuity,endpoint_error=end,green_replay=green,**rr)
        rows.append(rdict)
        for k,v in [('continuity',continuity),('endpoint',end),('green',green),('odd_profile',rr['odd_profile_replay']),('odd_projection',abs(rr['odd_projection_residual']))]+[(f'moment_{k}',abs(rr[f'moment_{k}_residual'])) for k in [1,3,5]]:err[k]=max(err.get(k,0),v)
        # A compact profile is provided for every lobe, not only selected examples.
        xx=np.linspace(0,1,101); yy=np.interp(xx,x,y); zz=np.interp(1-xx,x,y)
        profiles.extend(dict(lobe_id=int(lid),x=float(x0),Q=float(A+W*x0),omega=float(y0),even=float((y0+z0)/2),odd=float((y0-z0)/2)) for x0,y0,z0 in zip(xx,yy,zz))
    df=pd.DataFrame(rows); df.to_csv(out/'profile_moments.csv',index=False)
    pd.DataFrame(profiles).to_csv(out/'profile_samples.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':1})
    # Match ordered complete lobes only with equal counts and overlapping intervals across all 8 configurations.
    match=[]; status=[]; configs=[(h,m) for h in [1,2,4,8] for m in ['three_point','five_point']]
    for fam,group in df.groupby(FAM,sort=True):
        groups=[group[(group.q_stride==h)&(group.method==m)].sort_values('Q_open') for h,m in configs]; sizes=[len(g) for g in groups]
        state='MATCHED' if min(sizes)>0 and len(set(sizes))==1 else 'COUNT_OR_SUPPORT_MISMATCH'
        if state=='MATCHED':
            for i in range(sizes[0]):
                g=pd.DataFrame([v.iloc[i] for v in groups]); ov=min(g.Q_close)-max(g.Q_open)
                if ov<=0:state='NONOVERLAPPING';break
            if state=='MATCHED':
                for i in range(sizes[0]):
                    g=pd.DataFrame([v.iloc[i] for v in groups]); d=dict(zip(FAM,fam)); d.update(ordinal=i,lobe_ids=';'.join(str(int(v)) for v in g.lobe_id),Q_open_ref=g.iloc[0].Q_open,Q_close_ref=g.iloc[0].Q_close,common_overlap=min(g.Q_close)-max(g.Q_open))
                    for k in ['edge_defect','profile_defect','centroid_x','peak_x','mass_q50','mass_iqr','effective_width','central_half_mass','moment_1','moment_3','moment_5','odd_l1_cancellation']:
                        d[k+'_min']=g[k].min();d[k+'_max']=g[k].max();d[k+'_range']=g[k].max()-g[k].min()
                    match.append(d)
        status.append(dict(zip(FAM,fam),status=state,counts=';'.join(map(str,sizes))))
    mt=pd.DataFrame(match); mt.to_csv(out/'matched_stencil_moments.csv',index=False); pd.DataFrame(status).to_csv(out/'match_status.csv',index=False)
    (out/'kappa_postselection.csv').write_bytes(data[names[3]])
    metrics=['edge_defect','profile_defect','centroid_x','peak_x','mass_q50','mass_iqr','effective_width','central_half_mass','odd_l1_cancellation']
    quant=df[metrics].quantile([.05,.25,.5,.75,.95]).T;quant.to_csv(out/'population_quantiles.csv')
    # Self-contained HTML: interactive selectable normalized lobe; values are presentation samples only.
    import html
    import json as js
    packed={str(int(k)):v[['x','omega','even','odd']].to_numpy().tolist() for k,v in pd.DataFrame(profiles).groupby('lobe_id')}
    opts=''.join(f'<option value="{int(r.lobe_id)}">W{r.W_lo}–W{r.W_hi}, {r.method}, h={r.q_stride}, i={r.i}, j={r.j}, Q={r.Q_open:.3f}–{r.Q_close:.3f}</option>' for r in df.itertuples())
    page='''<!doctype html><meta charset="utf-8"><title>v14 extended profiles</title><style>body{font:16px system-ui;max-width:980px;margin:32px auto;padding:10px}canvas{width:100%;border:1px solid #ccc}select{max-width:100%}</style><h1>Population Geometry v14 — extended profiles</h1><p>Normalized Q; profile and reflected profile, even and odd components. Display samples only; CSV integrals use exact affine cells.</p><select id="sel">'''+opts+'''</select><canvas id="cv" width="920" height="460"></canvas><p>Blue: profile; orange: reflected; green: even; purple: odd.</p><script>const data='''+js.dumps(packed,separators=(',',':'))+''';function draw(){const a=data[sel.value],c=cv.getContext('2d'),m=Math.max(...a.map(v=>v[1]));c.clearRect(0,0,920,460);c.strokeStyle='#bbb';c.beginPath();c.moveTo(50,300);c.lineTo(890,300);c.moveTo(470,25);c.lineTo(470,440);c.stroke();for(const [col,f] of [['#3478ad',v=>v[1]],['#d97732',v=>2*v[2]-v[1]],['#299a7a',v=>v[2]],['#8855a8',v=>v[3]]]){c.strokeStyle=col;c.lineWidth=2;c.beginPath();a.forEach((v,i)=>{const x=50+840*v[0],y=300-260*f(v)/m;i?c.lineTo(x,y):c.moveTo(x,y)});c.stroke()}c.fillStyle='#444';c.fillText('0',50,455);c.fillText('1',880,455);c.fillText('normalized overlap',50,20)}sel.onchange=draw;draw()</script>'''
    (out/'extended_profile_symmetry.html').write_text(page,encoding='utf-8')
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v13_manifest_sha256=manifest,v13_hashes_verified=len(hashes),parent_lobes=len(lob),valid_closed_lobes=len(df),excluded_lobes=len(lob)-len(df),matched_lobe_families=len(mt),matched_windows=int(sum(s['status']=='MATCHED' for s in status)),match_status_counts=pd.Series([s['status'] for s in status]).value_counts().to_dict(),small_edge_count=int((df.edge_defect<.005).sum()),small_edge_large_profile=int(((df.edge_defect<.005)&(df.profile_defect>.01)).sum()),profile_range_smaller_than_edge_range=int((mt.profile_defect_range<mt.edge_defect_range).sum()),max_replay_errors=err,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Inherited nominal affine primitive geometry, no new solver data or physical symmetry/stability certification','Closed uncensored v13 valid lobes only; excluded lobes retained in parent','Endpoint residual checked before setting zero; ties in peak location reported first and last','Concentration is normalized area of overlap, not physical density; effective width is inverse participation of normalized profile','Odd-profile jump split inherits symmetric v13 convention; projected L1 contribution is signed and not causal','Matched families require equal counts and common overlap in all eight stencils; correlated data, no extrapolation','Kappa copied unchanged, postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n'); (out/'output_sha256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'))
    print(json.dumps(report,indent=2)); print(quant.to_string())
if __name__=='__main__':main()
