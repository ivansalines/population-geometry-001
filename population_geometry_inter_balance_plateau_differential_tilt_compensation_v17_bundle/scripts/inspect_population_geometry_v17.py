#!/usr/bin/env python3
"""Inter-balance tilt budgets on authenticated nominal affine profiles."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
from primitive_reference_v15 import KEY,EX,interp,overlap,quantile
TOL=1e-8

def terms(v,d):
    a,b,c,e=v.T; da,db,dc,de=d.T
    P=np.column_stack([a+c,b+e]); D=np.column_stack([c-a,e-b]); dp=np.column_stack([da+dc,db+de]); dd=np.column_stack([dc-da,de-db]); gap=abs(D[:,1])-abs(D[:,0]); dg=np.sign(gap)*(np.sign(D[:,1])*dd[:,1]-np.sign(D[:,0])*dd[:,0])
    ok=(a*c<0)&(b*e<0)&(a*b>0)&((abs(b)-abs(a))*(abs(e)-abs(c))>=0)
    return ok,P,dp,dg,(abs(gap)-abs(P[:,0])-abs(P[:,1]))/2

def level_width(k,y,h):
    lo=np.minimum(y[:-1],y[1:]);hi=np.maximum(y[:-1],y[1:]);f=np.zeros(len(lo));f[lo>=h]=1;m=(lo<h)&(hi>h);f[m]=(hi[m]-h)/(hi[m]-lo[m]);return float(np.diff(k)@f)

def budget(d,g,w1,w2):
    t=g-w1+w2; den=float(d@(abs(g)+w1+w2));return t,1-float(d@abs(t))/den if den else np.nan,1-abs(float(d@t))/den if den else np.nan

def selftest():
    d=np.array([.5,.5]);t,c,n=budget(d,np.array([1.,-1.]),np.array([3.,1.]),np.array([2.,2.]));assert np.allclose(t,0) and c==n==1
    t,c,n=budget(d,np.array([1.,-1.]),np.ones(2),np.ones(2));assert n==1 and c<1
    assert abs(level_width(np.array([0.,1.,2.,3.]),np.array([0.,1.,1.,0.]),.9)-1.2)<1e-14
    print('SELF TEST PASS: local and integrated compensation, exact superlevel width',flush=True)

def main():
    ap=argparse.ArgumentParser()
    for i in [8,13,16]:ap.add_argument(f'--parent-v{i}')
    ap.add_argument('--out-dir',default='population_geometry_v17');ap.add_argument('--self-test',action='store_true');a=ap.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()),'Output must be empty'
    b8,h8,m8=authenticated(a.parent_v8,'pair_fields.csv.gz',['pair_fields.csv.gz']);b13,h13,m13=authenticated(a.parent_v13,'active_subcells.csv.gz',['active_subcells.csv.gz','run_report.json']);b16,h16,m16=authenticated(a.parent_v16,'lobe_balance_geometry.csv',['lobe_balance_geometry.csv','isolated_balance_cusps.csv','matched_balance_persistence.csv','kappa_postselection.csv','run_report.json']);r16=json.loads(b16['run_report.json']);assert r16['v8_manifest_sha256']==m8 and r16['v13_manifest_sha256']==m13 and json.loads(b13['run_report.json'])['v8_manifest_sha256']==m8
    F=csv(b16['lobe_balance_geometry.csv']);assert F.lobe_id.is_unique;C=csv(b16['isolated_balance_cusps.csv']);pg=csv(b8['pair_fields.csv.gz'],True).groupby(KEY,sort=False);cg=csv(b13['active_subcells.csv.gz'],True).groupby(EX,sort=False);cusps={i:g.sort_values('Q_event') for i,g in C.groupby('lobe_id')};cache={};rows=[];sub=[];err={'slope_rel':0.,'endpoint_budget_rel':0.,'Q50_abs':0.}
    for r in F.itertuples(index=False):
        A,B=r.Q_open,r.Q_close;W=B-A;key=tuple(getattr(r,k) for k in KEY);ex=key+(r.i,r.j);row={k:getattr(r,k) for k in EX+['center','width','lobe_id','Q_open','Q_close','width_Q','root_inside','Q_root','Q50','Qpeak']};row['status']='ROOT_COUNT';rows.append(row)
        if r.balance_i_roots!=1 or r.balance_j_roots!=1:continue
        qi,qj=float(r.balance_i_Q),float(r.balance_j_Q);q1,q2=sorted([qi,qj]);row.update(q1=q1,q2=q2,first_pair='i' if qi<qj else 'j',inter_width=q2-q1,inter_width_fraction=(q2-q1)/W)
        if q2-q1<=TOL:row['status']='COINCIDENT';continue
        cc=cusps.get(r.lobe_id);row['status']='ENDPOINT_CUSP_NOT_ISOLATED'
        if cc is None or len(cc)!=2 or max(abs(cc.Q_event.to_numpy()-[q1,q2]))>TOL or set(cc.pair)!={'i','j'}:continue
        if key not in cache:
            z=pg.get_group(key).sort_values(['Q','radius']);n=int(r.width)//2;q=z.Q.to_numpy().reshape(-1,n)[:,0];assert np.all(np.diff(q)==1);cache[key]=(q,z.L.to_numpy().reshape(-1,n),z.R.to_numpy().reshape(-1,n))
        q,L,R=cache[key];p=np.column_stack([L[:,r.i-1],L[:,r.j-1],R[:,r.i-1],R[:,r.j-1]])
        c=cg.get_group(ex);c=c[(c.Q_left>=A)&(c.Q_right<=B)].sort_values('Q_left');l=c.Q_left.to_numpy();u=c.Q_right.to_numpy();s=c.slope.to_numpy();mid=c.overlap_mid.to_numpy();assert len(l) and l[0]==A and u[-1]==B and np.max(abs(l[1:]-u[:-1]),initial=0)<TOL
        k=np.r_[l,u[-1]];y=np.r_[mid-s*(u-l)/2,(mid+s*(u-l)/2)[-1]];pk=y.max();scale=max(abs(s).max(),1e-30);assert max(abs(y[[0,-1]]))/pk<1e-8;y[[0,-1]]=0
        z1,z2=[int(np.argmin(abs(k-t))) for t in [q1,q2]];assert max(abs(k[[z1,z2]]-[q1,q2]))<=TOL
        row['status']='INTERVAL_INELIGIBLE'
        if not 0<z1<z2<len(k)-1:continue
        l,u=l[z1:z2],u[z1:z2];d=u-l;m=(l+u)/2;v=interp(q,p,m);idx=np.searchsorted(q,m,side='right')-1;dp=(p[idx+1]-p[idx])/(q[idx+1]-q[idx])[:,None];ok,P,der,g,ov=terms(v,dp);order=[0,1] if qi<qj else [1,0];w1=abs(der[:,order[0]]);w2=abs(der[:,order[1]]);t,comp,netcomp=budget(d,g,w1,w2)
        signok=(np.sign(P[:,order[0]])*der[:,order[0]]>=0)&(np.sign(P[:,order[1]])*der[:,order[1]]<=0)
        for f in [.25,.75]:
            vq=interp(q,p,l+f*d);oq,pq,dq,gq,yq=terms(vq,dp);ok &= oq & (abs(yq-overlap(vq).sum(1))<=1e-8*pk) & (abs(gq-g)<=1e-8*scale)
        se=abs(t/2-s[z1:z2])/scale
        if not np.all(ok&signok&(ov>0)&(se<=1e-7)):continue
        err['slope_rel']=max(err['slope_rel'],float(se.max()));span=float(d.sum());ds=float(y[z2]-y[z1]);pred=float(d@t/2);rel=abs(pred-ds)/max(pk,1e-30);err['endpoint_budget_rel']=max(err['endpoint_budget_rel'],rel);assert rel<1e-8
        yy=y[z1:z2+1];ss=s[z1:z2];ext=max(abs(s[z1-1]),abs(s[z2]),1e-30);tol=1e-8*scale;tilt=pred/span;tv=float(d@abs(ss));q50=quantile(k,y,.5);err['Q50_abs']=max(err['Q50_abs'],abs(q50-r.Q50));assert abs(q50-r.Q50)<1e-7
        peaknodes=k[abs(y-pk)<=1e-10*pk];state='FLAT_SCREENED' if max(abs(ss))<=tol else ('DECREASING' if max(ss)<=tol and min(ss)<-tol else ('INCREASING' if min(ss)>=-tol and max(ss)>tol else 'MIXED'))
        row.update(status='ELIGIBLE',interval_subcells=len(d),interval_state=state,inter_slope_mean=tilt,outer_slope_scale=ext,relative_tilt=tilt/ext,relative_max_slope=float(max(abs(ss))/ext),G_mean=float(d@g/span),w1_mean=float(d@w1/span),w2_mean=float(d@w2/span),local_compensation=comp,net_compensation=netcomp,endpoint_height_difference=ds,endpoint_height_difference_over_peak=ds/pk,inter_height_range_over_peak=float(np.ptp(yy)/pk),inter_total_variation_over_peak=tv/pk,net_to_variation=abs(ds)/tv if tv else np.nan,endpoint_tie_tilt=-tilt,near_peak_width_001=level_width(k,y,.999*pk),near_peak_width_01=level_width(k,y,.99*pk),inter_near_peak_fraction_001=level_width(k[z1:z2+1],yy,.999*pk)/span,inter_near_peak_fraction_01=level_width(k[z1:z2+1],yy,.99*pk)/span,peak_hull_left=float(peaknodes.min()),peak_hull_right=float(peaknodes.max()),peak_inside=bool(np.all((peaknodes>=q1-TOL)&(peaknodes<=q2+TOL))),peak_at_first=bool(abs(y[z1]-pk)<=1e-10*pk),peak_at_second=bool(abs(y[z2]-pk)<=1e-10*pk),Q50_replay=q50,Q50_in_interval=bool(q1<=q50<=q2),Q50_interval_coordinate=(q50-q1)/(q2-q1),first_cusp_class=cc.predicted_class.iloc[0],second_cusp_class=cc.predicted_class.iloc[1])
        for i in range(len(d)):sub.append(dict(lobe_id=r.lobe_id,Q_left=l[i],Q_right=u[i],G_prime=g[i],w1=w1[i],w2=w2[i],residual=t[i],predicted_slope=t[i]/2,observed_slope=ss[i],slope_error_relative=se[i]))
    R=pd.DataFrame(rows);E=R[R.status=='ELIGIBLE'].copy();assert len(R)==len(F) and len(E)>0;R.to_csv(out/'inter_balance_lobes.csv',index=False);pd.DataFrame(sub).to_csv(out/'tilt_subcells.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':1});M=[];ix=R.set_index('lobe_id')
    for m in csv(b16['matched_balance_persistence.csv']).itertuples(index=False):
        g=ix.loc[[int(x) for x in m.lobe_ids.split(';')]];h=g[g.status=='ELIGIBLE'];row=dict(W_lo=m.W_lo,W_hi=m.W_hi,i=m.i,j=m.j,ordinal=m.ordinal,lobe_ids=m.lobe_ids,eligible_count=len(h),all_eight=len(h)==8,Q50_range=float(g.Q50.max()-g.Q50.min()),Qpeak_range=float(g.Qpeak.max()-g.Qpeak.min()))
        if len(h):row.update(states=';'.join(h.interval_state),monotone_reversal=bool({'INCREASING','DECREASING'}<=set(h.interval_state)),first_only=int((h.peak_at_first&~h.peak_at_second).sum()),second_only=int((h.peak_at_second&~h.peak_at_first).sum()),both=int((h.peak_at_first&h.peak_at_second).sum()),local_compensation_min=h.local_compensation.min(),local_compensation_max=h.local_compensation.max(),inter_width_min=h.inter_width.min(),inter_width_max=h.inter_width.max(),peak_hull_union=h.peak_hull_right.max()-h.peak_hull_left.min(),peak_hull_common=max(0.,h.peak_hull_right.min()-h.peak_hull_left.max()),relative_max_slope_max=h.relative_max_slope.max(),peak_vs_Q50_range_ratio=row['Qpeak_range']/row['Q50_range'] if row['Q50_range'] else np.nan)
        M.append(row)
    M=pd.DataFrame(M);M.to_csv(out/'matched_tilt_persistence.csv',index=False);S=[]
    for center,g in R.groupby('center'):
        h=g[g.status=='ELIGIBLE'];row=dict(center=center,lobes=len(g),eligible=len(h),root_inside_eligible=int(h.root_inside.sum()))
        for col in ['inter_width_fraction','local_compensation','net_compensation','relative_max_slope','inter_height_range_over_peak','inter_near_peak_fraction_001','near_peak_width_001']:row[col+'_median']=h[col].median()
        for state in ['INCREASING','DECREASING','MIXED','FLAT_SCREENED']:row[state]=int((h.interval_state==state).sum())
        S.append(row)
    S=pd.DataFrame(S);S.to_csv(out/'center_tilt_summary.csv',index=False);(out/'kappa_postselection.csv').write_bytes(b16['kappa_postselection.csv']);report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v8_manifest_sha256=m8,v13_manifest_sha256=m13,v16_manifest_sha256=m16,hashes_verified={'v8':len(h8),'v13':len(h13),'v16':len(h16)},lobes=len(R),status_counts=R.status.value_counts().to_dict(),eligible_subcells=len(sub),states=E.interval_state.value_counts().to_dict(),single_subcell=int((E.interval_subcells==1).sum()),relative_max_slope_below_01=int((E.relative_max_slope<.01).sum()),relative_max_slope_below_05=int((E.relative_max_slope<.05).sum()),peak_inside=int(E.peak_inside.sum()),matched_families=len(M),all_eight=int(M.all_eight.sum()),all_eight_monotone_reversal=int((M.all_eight & M.monotone_reversal.eq(True)).sum()),errors=err,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Nominal affine geometry, not time or physical curvature','Exactly one isolated crossing per pair, both eligible v16 cusps; branch and slope checked on every internal subcell','Compensation local L1 vs signed integrated residual, no independent prediction','Endpoint-tie tilt is a hypothetical additive slope on the interval only, not a perturbation of solver or entire lobe','Flat screen 1e-8 times maximum absolute lobe slope; near-peak thresholds 0.1% and 1% of height, not uncertainty','Matched families inherited, correlated stencils and windows; excluded cases retained','Kappa copied unchanged, postselection only']);(out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'));print(json.dumps(report,indent=2));print(S.to_string(index=False),flush=True)
if __name__=='__main__':main()
