#!/usr/bin/env python3
"""Rebuild integer Q stencils from archived energies; audit differential slope compensation."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha,roots as screened_roots
from parent_v3_reference import load,pairs
W=np.array([-5.,9.,-5.,1.]); V=W/np.sqrt(132.); K0=np.outer(V,V)
OLD=[1,2,4,8]; KEY=['W_lo','W_hi','q_stride','method']; VAR=['raw']+[f'normalized_h{h}' for h in OLD]
def norm(x): return float(np.linalg.norm(x))
def roots(q,y):
    a,b=y[:-1],y[1:]; j=np.flatnonzero(((a<0)&(b>0))|((a>0)&(b<0)))
    r=list(q[j]-a[j]*(q[j+1]-q[j])/(b[j]-a[j])); r.extend(q[k] for k in np.flatnonzero(y==0) if 0<k<len(y)-1 and y[k-1]*y[k+1]<0)
    return sorted(map(float,r))
def interp(q,Y,x): return np.array([np.interp(x,q,y) for y in Y])
def contrasts(u): return np.diff(u)*np.array([5.,-4.,1.])
def compensation(z):
    den=np.sum(abs(z)); return 1-abs(sum(z))/den if den else np.nan
def selftest():
    u=np.array([1.,2.,4.,8.]); assert abs(sum(contrasts(u))-W@u)<1e-14
    q=np.arange(21.); x=np.array([9.1,9.3,9.6,10.]); s=np.array([1.,1.1,.9,1.2]); Y=s[:,None]*(q-x[:,None]); a=10.; y=interp(q,Y,a); F=x+K0@y/s; Yp=(np.eye(4)-K0)@Y; actual=np.array([roots(q,z)[0] for z in Yp]); aa=K0[:,1]/K0[1,1]; bb=K0[1,:]; pred=(bb@s)*aa*(F-a)/(s-K0@s); assert norm(actual-F-pred)<1e-13
    print('SELF TEST PASS: differential contrast, affine rank-one identity',flush=True)
def main():
    p=argparse.ArgumentParser(); [p.add_argument('--parent-v'+str(i),default='population_geometry_v'+str(i)) for i in [1,2,18,25]]; p.add_argument('--out-dir',default='population_geometry_v26'); p.add_argument('--self-test',action='store_true'); a=p.parse_args(); selftest()
    if a.self_test:return
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True); assert not any(out.iterdir()),'Output must be empty'
    e,w0,q0,_,meta=load(a.parent_v1,a.parent_v2)
    b18,h18,m18=authenticated(a.parent_v18,'root_inventory.csv',['root_inventory.csv','run_report.json']); b25,h25,m25=authenticated(a.parent_v25,'affine_rank_one_factorization.csv',['affine_rank_one_factorization.csv','signed_radial_geometry.csv','kappa_postselection.csv','run_report.json'])
    R=csv(b18['root_inventory.csv']); A25=csv(b25['affine_rank_one_factorization.csv']).set_index(KEY+['variant']); G25=csv(b25['signed_radial_geometry.csv']).set_index(KEY+['variant']); assert A25.index.is_unique and G25.index.is_unique
    comps=sorted(set(zip(R.W_lo,R.W_hi))); old=R.groupby(KEY); fields={}; grids={}; fieldrows=[]; windows=[]; inventory=[]; proj=[]; replay=[]; scales=[]; kap=[]
    for h in range(1,17):
        i,j,J,_,_,_,_,_,_,f=pairs(e,1,h); z=pd.DataFrame(dict(W_lo=i+w0,Q=j+q0,J=J,screen=f)); assert not z.duplicated(['W_lo','Q']).any(); fields[h]=z.set_index(['W_lo','Q'])
    for h in range(1,9):
        z=fields[h].copy(); z['J5']=(4*z.J-fields[2*h].J.reindex(z.index))/3
        for method,col,mult in [('three_point','J',1),('five_point','J5',4)]:
            X=z[col].unstack('W_lo').sort_index(); FF=z.screen.unstack('W_lo').reindex_like(X)*mult; grids[h,method]=(X,FF)
            v=z[[col,'screen']].dropna().reset_index().rename(columns={col:'J'}); v['screen']*=mult; v['q_stride']=h; v['method']=method; fieldrows.append(v)
    for lo,hi in comps:
        width=hi-lo; center=(lo+hi)/2; cols=list(range(lo,hi)); common=None
        for X,FF in grids.values():
            good=X[cols].notna().all(axis=1)&FF[cols].notna().all(axis=1); qs=X.index[good].to_numpy(float); common=qs if common is None else np.intersect1d(common,qs)
        for (h,method),(X,FF) in grids.items():
            key=(lo,hi,h,method); base=dict(zip(KEY,key),width=width,center=center,historical=h in OLD); xx=X[cols].to_numpy(float); ff=FF[cols].to_numpy(float); q=X.index.to_numpy(float); ok=np.isfinite(xx).all(1)&np.isfinite(ff).all(1); xx=xx[ok]; ff=ff[ok]; q=q[ok]; cuts=np.r_[0,np.flatnonzero(np.diff(q)!=1)+1,len(q)]; candidates=[]
            for seg,(l,r) in enumerate(zip(cuts[:-1],cuts[1:])):
                if r-l<2:continue
                qs=q[l:r]; x=xx[l:r]; f=ff[l:r]; candidates += [(seg,l,r,z[2]) for z in screened_roots(qs,x.sum(1),f.sum(1))]
            row=dict(base,collective_candidates=len(candidates),support_samples=len(q),common_samples=len(common),status='COLLECTIVE_NOT_UNIQUE')
            if len(candidates)!=1: windows.append(row);continue
            seg,l,r,anc=candidates[0]; q=q[l:r]; x=xx[l:r]; Y=np.array([x[:,width//2-1-i]+x[:,(width+1)//2+i] for i in range(width//2)]); rr=[roots(q,y) for y in Y]; row.update(segment=seg,Q_root=anc,Q_min=q[0],Q_max=q[-1],status='PAIR_NOT_UNIQUE')
            for i,z in enumerate(rr):inventory.append(dict(base,i=i+1,root_count=len(z),roots=';'.join(map(str,z)),unique_Q=z[0] if len(z)==1 else np.nan))
            if not all(len(z)==1 for z in rr):windows.append(row);continue
            x=np.array([z[0] for z in rr]); order=';'.join(map(str,np.argsort(x)+1)) if len(x)==1 or np.min(np.diff(np.sort(x)))>1e-8 else 'TIED'; row.update(status='OK',pair_span_Q=np.ptp(x),permutation=order,roots_inside_common=bool(all(np.floor(z) in common and np.ceil(z) in common for z in np.r_[x,anc])))
            windows.append(row)
            if key in old.groups:
                d=old.get_group(key).sort_values('i'); replay.append(dict(base,root_error=abs(anc-d.Q_root.iloc[0]),pair_error=float(np.max(abs(x-d.unique_Q.to_numpy()))),segment_match=seg==d.segment.iloc[0],support_match=q[0]==d.Q_min.iloc[0] and q[-1]==d.Q_max.iloc[0]))
            for formula,k in [('11_over_12',11/12),('4pi_minus_1',1-1/(4*np.pi))]:
                for anchor,n in [('lower',lo),('center',center),('upper',hi)]:kap.append(dict(base,Q=anc,formula=formula,anchor=anchor,kappa=10*k*n/anc,reference=1/6))
            if width!=8:continue
            y0=interp(q,Y,anc); den=anc-x
            if np.any(abs(den)<1e-10):
                for variant in VAR:proj.append(dict(base,variant=variant,status='DEGENERATE_EFFECTIVE_SECANT'))
                continue
            s0=y0/den; sb=np.mean(s0)
            if np.any(abs(s0)<1e-30) or abs(sb)<1e-30:
                for variant in VAR:proj.append(dict(base,variant=variant,status='INVALID_SLOPE'))
                continue
            for variant in VAR:
                rec=dict(base,variant=variant,status='INVALID_NORMALIZATION')
                if variant=='raw': scale=np.ones(4)
                else:
                    nh=int(variant.split('h')[-1]); scale=(interp(q,Y,anc+nh)-interp(q,Y,anc-nh))/(2*nh) if q[0]<=anc-nh and anc+nh<=q[-1] else np.zeros(4)
                if np.any(abs(scale)<1e-30) or abs(np.mean(scale))<1e-30:proj.append(rec);continue
                S=scale/np.mean(scale); K=S[:,None]*K0/S[None,:]; aa=K[:,1]/K[1,1]; bb=K[1,:]; beta=float(bb@s0); z=contrasts(s0/sb/S); factor=9*S[1]/132; ps=s0-K@s0; F=x+(K@y0)/s0; Yp=(np.eye(4)-K)@Y; zr=[roots(q,yp) for yp in Yp]; rec.update(beta_normalized=beta/sb,beta_contrast_error=abs(beta/sb-factor*sum(z)),contrast_A=z[0],contrast_B=z[1],contrast_C=z[2],contrast_cancellation=compensation(z),contrast_AB_residual=z[0]+z[1],contrast_AB_cancellation=compensation(z[:2]),projected_root_counts=';'.join(map(str,map(len,zr))),**{f's{i+1}':s0[i] for i in range(4)})
                rec['status']='PROJECTED_NOT_UNIQUE'
                if not all(len(z)==1 for z in zr) or np.any(abs(ps)<1e-30):proj.append(rec);continue
                actual=np.array([z[0] for z in zr]); err=actual-F; mode=aa*(F-anc)*sb/ps; pred=beta/sb*mode; ix=np.clip(np.searchsorted(q,x,side='right')-1,0,len(q)-2); local_s=np.array([(Yp[i,k+1]-Yp[i,k])/(q[k+1]-q[k]) for i,k in enumerate(ix)]); g=-np.array([np.interp(x[i],q,Yp[i]) for i in range(4)]); local_shift=np.divide(g,local_s,out=np.full(4,np.nan),where=abs(local_s)>1e-30); path=actual-x-local_shift; slope_def=norm(local_s-ps)/norm(s0); forcing_def=norm((g-s0*(F-x)-(x-anc)*(K@s0))/s0); aff=bool(slope_def<1e-8 and forcing_def<1e-10 and norm(path)<1e-10); rec.update(status='OK',affine_screen=aff,slope_defect=slope_def,forcing_defect_Q=forcing_def,path_Q=norm(path),prediction_error_Q=norm(err-pred),error_Q=norm(err),radial_Q=float(V@err),radial_fraction=abs(V@err)/norm(err) if norm(err) else np.nan,complement_Q=norm(err-(V@err)*V),mode_radial_Q=float(V@mode),mode_norm_Q=norm(mode),sign_agrees=bool(np.sign(V@pred)==np.sign(V@err)),same_order=bool(np.array_equal(np.argsort(x),np.argsort(actual))),**{f'mode{i+1}':mode[i] for i in range(4)},**{f'error{i+1}':err[i] for i in range(4)},**{f'projected{i+1}':actual[i] for i in range(4)})
                if key+(variant,) in A25.index:
                    av=A25.loc[key+(variant,)]; gv=G25.loc[key+(variant,)]; rec.update(parent_beta_error=abs(beta/sb-av.beta_normalized),parent_error_vector_Q=norm(err-gv[[f'error{i+1}' for i in range(4)]].to_numpy(float)),parent_affine_match=aff==av.affine_screen)
                proj.append(rec)
    WINS=pd.DataFrame(windows); I=pd.DataFrame(inventory); P=pd.DataFrame(proj); RPL=pd.DataFrame(replay); OK=P[P.status=='OK'].copy()
    for (c,m,var),g in OK.groupby(['center','method','variant']):
        d=g.set_index('q_stride')
        for h in range(1,8):
            if h not in d.index or h+1 not in d.index:continue
            u,v=d.loc[h],d.loc[h+1]; a0=u[[f'mode{i+1}' for i in range(4)]].to_numpy(float); a1=v[[f'mode{i+1}' for i in range(4)]].to_numpy(float); angle=np.degrees(np.arccos(np.clip(a0@a1/(norm(a0)*norm(a1)),-1,1))) if norm(a0)*norm(a1)>0 else np.nan; scales.append(dict(center=c,method=m,variant=var,h_a=h,h_b=h+1,beta_a=u.beta_normalized,beta_b=v.beta_normalized,beta_sign_flip=bool(u.beta_normalized*v.beta_normalized<0),radial_sign_flip=bool(u.radial_Q*v.radial_Q<0),mode_angle_deg=angle,both_affine=bool(u.affine_screen and v.affine_screen)))
    SC=pd.DataFrame(scales); SUM=OK.groupby(['center','q_stride']).agg(rows=('error_Q','size'),affine=('affine_screen','sum'),beta_min=('beta_normalized','min'),beta_median=('beta_normalized','median'),beta_max=('beta_normalized','max'),cancellation_median=('contrast_cancellation','median'),mode_radial_median=('mode_radial_Q','median'),error_median=('error_Q','median'),radial_fraction_min=('radial_fraction','min'),radial_fraction_max=('radial_fraction','max')).reset_index(); WS=WINS[WINS.status=='OK'].groupby(['width','center','q_stride']).agg(rows=('pair_span_Q','size'),span_median=('pair_span_Q','median')).reset_index()
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',source=meta,parent_manifests={'v18':m18,'v25':m25},hashes_verified={'v18':len(h18),'v25':len(h25)},compositions=len(comps),windows=len(WINS),window_status=WINS.status.value_counts().to_dict(),projection_status=P.status.value_counts().to_dict(),affine_count=int(OK.affine_screen.sum()),historical_window_replay=len(RPL),historical_root_error_max=float(RPL.root_error.max()),historical_pair_error_max=float(RPL.pair_error.max()),historical_segment_match=int(RPL.segment_match.sum()),historical_support_match=int(RPL.support_match.sum()),historical_projection_replay=int(OK.parent_beta_error.notna().sum()),historical_beta_error_max=float(OK.parent_beta_error.max()),historical_vector_error_max=float(OK.parent_error_vector_Q.max()),historical_affine_match=int(OK.parent_affine_match.eq(True).sum()),contrast_identity_max=float(OK.beta_contrast_error.max()),python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Archived v1 energy values, not new solver runs; inherited v3 arithmetic and rectangular support','Only historical v18 compositions; all integer steps 1..8, two methods; 5-point uses h and 2h','Unique isolated sign crossings on piecewise affine profiles, no tangency certificate; screen for collective crossing only','Rank-one compensation applies to width 8 only; other widths report pair-root contraction','Normalized variants are separate projections; secant normalizations remain h=1,2,4,8 for comparison','Affine compatibility assessed retrospectively; no physical continuation or solver-admissibility claim','Correlated stencils; no statistical independence; kappa postselection only'])
    report.update(unit_field_rows=sum(len(f) for f in fieldrows),pair_root_rows=len(I),adjacent_integer_comparisons=len(SC),common_support_root_windows=int(WINS.roots_inside_common.eq(True).sum()),projection_order_preserved=int(OK.same_order.sum()))
    print(json.dumps(report,indent=2),flush=True); print(SUM[SUM.center==12].to_string(index=False),flush=True)
    assert len(RPL)==len(old) and report['historical_projection_replay']==len(A25),report
    assert RPL.segment_match.all() and RPL.support_match.all() and report['historical_affine_match']==len(A25),report
    assert report['historical_root_error_max']<1e-7 and report['historical_pair_error_max']<1e-7 and report['historical_vector_error_max']<1e-7 and report['historical_beta_error_max']<1e-7 and report['contrast_identity_max']<1e-12,report
    for name,df in [('windows',WINS),('pair_root_inventory',I),('slope_compensation',P),('historical_replay',RPL),('adjacent_integer_scales',SC),('center_stride_summary',SUM),('width_summary',WS),('kappa_new_postselection',pd.DataFrame(kap))]:df.to_csv(out/(name+'.csv'),index=False)
    pd.concat(fieldrows,ignore_index=True).to_csv(out/'rebuilt_unit_fields.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':1}); (out/'kappa_postselection.csv').write_bytes(b25['kappa_postselection.csv']); (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n'); (out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'))
if __name__=='__main__':main()
