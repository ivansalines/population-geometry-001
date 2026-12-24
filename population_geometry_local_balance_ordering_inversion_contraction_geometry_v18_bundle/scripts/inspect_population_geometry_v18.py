#!/usr/bin/env python3
"""Ordering and contraction of local balances on nominal affine fields."""
import argparse,itertools,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
KEY=['W_lo','W_hi','q_stride','method','root_id','segment']; CFG=['q_stride','method']; TOL=1e-8

def roots(q,p):
    a,b=p[:-1],p[1:]; j=np.flatnonzero(((a<0)&(b>0))|((a>0)&(b<0))); r=list(q[j]-a[j]*(q[j+1]-q[j])/(b[j]-a[j]));r.extend(q[k] for k in np.flatnonzero(p==0) if 0<k<len(p)-1 and p[k-1]*p[k+1]<0);return sorted(map(float,r))

def geometry(x):
    x=np.array(x); d=np.array([x[j]-x[i] for i,j in itertools.combinations(range(len(x)),2)]); rms=float(np.std(x));assert abs(d@d-len(x)**2*rms**2)<1e-10*max(1,d@d)
    return dict(span=float(np.ptp(x)),rms=rms,mean_abs_gap=float(np.mean(abs(d))),positive=int((d>TOL).sum()),negative=int((d< -TOL).sum()),ties=int((abs(d)<=TOL).sum()),permutation='TIED' if any(abs(d)<=TOL) else ';'.join(map(str,np.argsort(x)+1)))

def main():
    p=argparse.ArgumentParser();[p.add_argument('--parent-v'+str(i)) for i in [8,16,17]];p.add_argument('--out-dir',default='population_geometry_v18');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    assert roots(np.arange(5.),np.array([-1.,0.,1.,-1.,0.]))==[1.,2.5] and not roots(np.arange(4.),np.array([-1.,0.,0.,1.]));assert geometry([3,2,1])['permutation']=='3;2;1' and geometry([1,1,2])['permutation']=='TIED';print('SELF TEST PASS: crossing, zero interval, tie, permutation, spread identity',flush=True)
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()),'Output must be empty'
    b8,h8,m8=authenticated(a.parent_v8,'pair_fields.csv.gz',['pair_fields.csv.gz','root_replay.csv']);b16,h16,m16=authenticated(a.parent_v16,'lobe_balance_geometry.csv',['lobe_balance_geometry.csv','run_report.json']);b17,h17,m17=authenticated(a.parent_v17,'inter_balance_lobes.csv',['inter_balance_lobes.csv','kappa_postselection.csv','run_report.json']);r16=json.loads(b16['run_report.json']);r17=json.loads(b17['run_report.json']);assert r16['v8_manifest_sha256']==r17['v8_manifest_sha256']==m8 and r17['v16_manifest_sha256']==m16 and r16['v13_manifest_sha256']==r17['v13_manifest_sha256']
    P=csv(b8['pair_fields.csv.gz'],True);R=csv(b8['root_replay.csv']);F=csv(b16['lobe_balance_geometry.csv']).set_index('lobe_id');V=csv(b17['inter_balance_lobes.csv']);assert F.index.is_unique and V.lobe_id.is_unique and set(F.index)==set(V.lobe_id) and not R.duplicated(KEY).any();pg=P.groupby(KEY,sort=False);vg=V.groupby(KEY,sort=False);inventory=[];win=[];pairs=[];lobes=[];vectors={};err=0.
    for rr in R.itertuples(index=False):
        key=tuple(getattr(rr,k) for k in KEY);base=dict(zip(KEY,key));base.update(center=rr.center,width=rr.width,Q_root=rr.Q_root);g=pg.get_group(key);ids=[];rs=[];n=int(rr.width)//2
        for i,(radius,z) in enumerate(g.groupby('radius',sort=True),1):
            z=z.sort_values('Q');q=z.Q.to_numpy(float);assert np.all(np.diff(q)==1);pos=roots(q,z.L.to_numpy()+z.R.to_numpy());rs.append(pos);left,right=int(z.W_pair_left.iloc[0]),int(z.W_pair_right.iloc[0]);assert z.W_pair_left.nunique()==z.W_pair_right.nunique()==1;ids.append((left,right));inventory.append(dict(base,i=i,radius=radius,W_pair_left=left,W_pair_right=right,Q_min=q[0],Q_max=q[-1],root_count=len(pos),roots=';'.join(map(str,pos)),unique_Q=pos[0] if len(pos)==1 else np.nan))
        assert len(rs)==n;v=vg.get_group(key) if key in vg.groups else V.iloc[:0];e=v[v.status=='ELIGIBLE'];sel={i:[] for i in range(1,n+1)}
        for l in e.itertuples(index=False):
            qi,qj=(l.q1,l.q2) if l.first_pair=='i' else (l.q2,l.q1);f=F.loc[l.lobe_id];d=max(abs(qi-float(f.balance_i_Q)),abs(qj-float(f.balance_j_Q)),min(abs(qi-x) for x in rs[l.i-1]),min(abs(qj-x) for x in rs[l.j-1]));err=max(err,d);assert d<=TOL;sel[l.i].append(qi);sel[l.j].append(qj);delta=qj-qi;peak='BOTH' if l.peak_at_first and l.peak_at_second else ('FIRST' if l.peak_at_first else ('SECOND' if l.peak_at_second else 'INTERIOR'));pid=('i' if (peak=='FIRST')==(l.first_pair=='i') else 'j') if peak in ('FIRST','SECOND') else peak
            lobes.append(dict(base,lobe_id=l.lobe_id,i=l.i,j=l.j,Qi=qi,Qj=qj,delta=delta,sign=int(np.sign(delta)),interval_state=l.interval_state,relative_tilt=l.relative_tilt,peak_endpoint=peak,peak_pair=pid,Qpeak=l.Qpeak,Q50=l.Q50,Q50_in_interval=l.Q50_in_interval,local_compensation=l.local_compensation,inter_width_fraction=l.inter_width_fraction,root_inside=l.root_inside))
        expected=n*(n-1)//2;consistent=all(not xs or np.ptp(xs)<=TOL for xs in sel.values());complete=bool(consistent and all(sel.values()) and e[['i','j']].drop_duplicates().shape[0]==expected and len(e)==expected);unique=all(len(x)==1 for x in rs);row=dict(base,expected_pairs=expected,eligible_lobes=len(e),selected_complete=complete,selected_consistent=consistent,unique_segment_roots=unique,missing_pair_count=sum(not x for x in rs),multiple_pair_count=sum(len(x)>1 for x in rs))
        for mode,x in [('segment',[x[0] for x in rs] if unique else None),('selected',[np.mean(sel[i]) for i in range(1,n+1)] if complete else None)]:
            if x is None:continue
            row.update({mode+'_'+k:v for k,v in geometry(x).items()});vectors[key,mode]=dict(zip(ids,x));row[mode+'_mean_offset']=float(np.mean(x)-rr.Q_root)
            for i,j in itertools.combinations(range(n),2):pairs.append(dict(base,mode=mode,i=i+1,j=j+1,Qi=x[i],Qj=x[j],delta=x[j]-x[i],delta_per_rank=(x[j]-x[i])/(j-i),sign=0 if abs(x[j]-x[i])<=TOL else int(np.sign(x[j]-x[i]))))
        win.append(row)
    W=pd.DataFrame(win);I=pd.DataFrame(inventory);D=pd.DataFrame(pairs);L=pd.DataFrame(lobes);assert len(L)==int((V.status=='ELIGIBLE').sum());trans=[];nested=[];mins=[];summary=[];persist=[]
    for mode in ['segment','selected']:
        H=W[W[mode+'_permutation'].notna()];J=D[D['mode']==mode]
        for (width,step,method),g in H.groupby(['width']+CFG):
            g=g.sort_values('center');g=g[~g.center.duplicated(False)];m=g[mode+'_span'].min()
            if len(g):mins.append(dict(mode=mode,width=width,q_stride=step,method=method,centers=len(g),minimum_centers=';'.join(map(str,g.loc[abs(g[mode+'_span']-m)<=TOL,'center'])),minimum_span=m))
            for u,v in zip(g.iloc[:-1].itertuples(index=False),g.iloc[1:].itertuples(index=False)):
                if v.center-u.center!=1:continue
                x=list(vectors[tuple(getattr(u,k) for k in KEY),mode].values());y=list(vectors[tuple(getattr(v,k) for k in KEY),mode].values())
                for i,j in itertools.combinations(range(len(x)),2):
                    d0=x[j]-x[i];d1=y[j]-y[i];flip=bool(abs(d0)>TOL and abs(d1)>TOL and d0*d1<0);trans.append(dict(mode=mode,width=width,q_stride=step,method=method,center_left=u.center,center_right=v.center,i=i+1,j=j+1,delta_left=d0,delta_right=d1,opposite_order=flip,secant_zero_center=u.center-d0/(d1-d0) if flip else np.nan))
        for (center,step,method),g in H.groupby(['center']+CFG):
            for u,v in itertools.combinations(g.sort_values('width').itertuples(index=False),2):
                if u.width==v.width:continue
                x=vectors[tuple(getattr(u,k) for k in KEY),mode];y=vectors[tuple(getattr(v,k) for k in KEY),mode];common=sorted(set(x)&set(y))
                if common:nested.append(dict(mode=mode,center=center,q_stride=step,method=method,inner_width=u.width,outer_width=v.width,common_physical_pairs=len(common),inner_pairs=len(x),max_common_root_difference=max(abs(x[k]-y[k]) for k in common),same_common_order=all(np.sign(x[b]-x[a])==np.sign(y[b]-y[a]) for a,b in itertools.combinations(common,2))))
        for (width,center),g in H.groupby(['width','center']):
            j=J[(J.width==width)&(J.center==center)];summary.append(dict(mode=mode,width=width,center=center,windows=len(g),span_median=g[mode+'_span'].median(),rms_median=g[mode+'_rms'].median(),mean_abs_gap_median=g[mode+'_mean_abs_gap'].median(),positive=int((j.sign==1).sum()),negative=int((j.sign==-1).sum()),ties=int((j.sign==0).sum()),permutations='|'.join(sorted(set(g[mode+'_permutation'])))))
        for (lo,hi,rid),g in W.groupby(['W_lo','W_hi','root_id']):
            h=g[g[mode+'_permutation'].notna()];count=len(h[CFG].drop_duplicates());persist.append(dict(mode=mode,W_lo=lo,W_hi=hi,root_id=rid,center=(lo+hi)/2,config_count=count,all_eight=count==8 and len(h)==8,permutation_count=h[mode+'_permutation'].nunique(),permutations='|'.join(sorted(set(h[mode+'_permutation']))),span_min=h[mode+'_span'].min(),span_max=h[mode+'_span'].max()))
    T=pd.DataFrame(trans);N=pd.DataFrame(nested);M=pd.DataFrame(mins);S=pd.DataFrame(summary);A=pd.DataFrame(persist)
    for name,df in [('root_inventory',I),('window_order_geometry',W),('signed_pair_gaps',D),('eligible_lobe_order_tilt',L),('adjacent_order_brackets',T),('nested_pair_consistency',N),('fixed_width_minima',M),('center_width_summary',S),('stencil_order_persistence',A)]:df.to_csv(out/(name+'.csv'),index=False)
    (out/'kappa_postselection.csv').write_bytes(b17['kappa_postselection.csv']);report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v8_manifest_sha256=m8,v16_manifest_sha256=m16,v17_manifest_sha256=m17,hashes_verified={'v8':len(h8),'v16':len(h16),'v17':len(h17)},windows=len(W),pair_root_inventories=len(I),unique_segment_windows=int(W.unique_segment_roots.sum()),selected_complete_windows=int(W.selected_complete.sum()),eligible_lobes=len(L),max_replay_root_error=err,nested_comparisons=len(N),nested_max_root_difference=float(N.max_common_root_difference.max()),nested_order_disagreements=int((~N.same_common_order).sum()),adjacent_opposite_order_counts=T.groupby('mode').opposite_order.sum().to_dict(),all_eight_order_persistence={mode:{'families':len(g),'same_permutation':int((g.permutation_count==1).sum())} for mode,g in A[A.all_eight].groupby('mode')},python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Nominal affine crossings on root-bearing segments only; no new solver data or physical time','Unique segment mode requires one isolated sign crossing per pair; zero intervals and tangencies excluded','Selected mode requires exactly one eligible v17 lobe per exchange and consistent shared roots','Adjacent centers use rank roles, not identical physical winding pairs; secant zero is descriptive, not a measured continuous crossing','Nested comparisons use exact physical pair labels at fixed center; correlated windows and stencils','Coordinate tie screen 1e-8 Q is numerical only; kappa unchanged postselection'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2,default=lambda x:x.item())+'\n');(out/'output_sha256.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'));print(json.dumps(report,indent=2,default=lambda x:x.item()));print(S.to_string(index=False),flush=True)
if __name__=='__main__':main()
