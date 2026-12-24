#!/usr/bin/env python3
"""Radial residual versus local root response: projection and anchor sensitivity."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
KEY=['W_lo','W_hi','q_stride','method','root_id','segment']
W=np.array([-5.,9.,-5.,1.]); WW=W@W; TOL=1e-8

def residual(x): return float(W@(x-x.mean()))
def interp(q,Y,a): return np.array([np.interp(a,q,y) for y in Y])
def roots(q,p):
    a,b=p[:-1],p[1:]; j=np.flatnonzero(((a<0)&(b>0))|((a>0)&(b<0)))
    z=list(q[j]-a[j]*(q[j+1]-q[j])/(b[j]-a[j])); z.extend(q[k] for k in np.flatnonzero(p==0) if 0<k<len(p)-1 and p[k-1]*p[k+1]<0)
    return sorted(map(float,z))
def project(Y): return Y-W[:,None]*(W@Y)[None,:]/WW
def slope(q,Y,a,h):
    if a-h<q[0] or a+h>q[-1]: return None
    return (interp(q,Y,a+h)-interp(q,Y,a-h))/(2*h)
def screened_sign(x): return np.where(abs(x)<=TOL,0,np.sign(x))
def stats(pred,x,i):
    keep=np.arange(4)!=i; d=x[i]-x[keep]; dp=pred-x[keep]
    return dict(predicted=pred,error=pred-x[i],abs_error=abs(pred-x[i]),all_orders=bool(np.all(screened_sign(d)==screened_sign(dp))))
def selftest():
    q=np.arange(-10.,11.); t=(np.arange(4)+.5)**2
    x=1+.1*t; Y=q[None,:]-x[:,None]; assert np.max(abs(W@project(Y)))<1e-12
    assert abs(residual(x))<1e-12
    # Zero primitive residual does not imply zero root residual for unequal slopes.
    s=1+.2*t; Y=s[:,None]*q[None,:]-(1+.1*t)[:,None]
    assert np.max(abs(W@Y))<1e-11
    xr=(1+.1*t)/s; assert abs(residual(xr))>1e-4
    assert max(abs(roots(q,y)[0]-z) for y,z in zip(Y,xr))<1e-12
    print('SELF TEST PASS: projection, parity residual, unequal-response counterexample, root replay',flush=True)

def main():
    p=argparse.ArgumentParser(); [p.add_argument('--parent-v'+str(i)) for i in [8,18,20]];p.add_argument('--out-dir',default='population_geometry_v21');p.add_argument('--self-test',action='store_true'); a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()),'Output must be empty'
    b8,h8,m8=authenticated(a.parent_v8,'pair_fields.csv.gz',['pair_fields.csv.gz']);b18,h18,m18=authenticated(a.parent_v18,'root_inventory.csv',['root_inventory.csv','run_report.json']);b20,h20,m20=authenticated(a.parent_v20,'primitive_holdout.csv',['primitive_holdout.csv','even_radial_residuals.csv','run_report.json','kappa_postselection.csv']);j18=json.loads(b18['run_report.json']);j20=json.loads(b20['run_report.json']);assert j18['v8_manifest_sha256']==m8 and j20['parent_manifests']['v8']==m8 and j20['parent_manifests']['v18']==m18
    I=csv(b18['root_inventory.csv']);P=csv(b8['pair_fields.csv.gz'],True);H=csv(b20['primitive_holdout.csv']); H=H[H.model=='PRIMITIVE_EVEN_QUADRATIC'].set_index(KEY+['held_i']);D20=csv(b20['even_radial_residuals.csv']).set_index(KEY); assert H.index.is_unique and D20.index.is_unique
    V={}; A=[]; F=[]; E=[]; U=[]; maxroot=maxD=maxsplit=maxproj=maxhold=0.;pg=P.groupby(KEY,sort=False)
    for key,g in I[I.width==8].groupby(KEY,sort=True):
        g=g.sort_values('i');x=g.unique_Q.to_numpy(float);r=g.radius.to_numpy(float); assert np.array_equal(r,np.arange(4)+.5) and (g.root_count==1).all();base=dict(zip(KEY,key),center=float(g.center.iloc[0]));pp=pg.get_group(key);qs=[];ys=[]
        for rr in g.itertuples(index=False):
            z=pp[pp.radius==rr.radius].sort_values('Q');q=z.Q.to_numpy(float);y=z.L.to_numpy(float)+z.R.to_numpy(float);assert np.all(np.diff(q)==1) and np.max(abs(y-z.P.to_numpy(float)))<1e-18;assert (z.W_pair_left==rr.W_pair_left).all() and (z.W_pair_right==rr.W_pair_right).all();zz=roots(q,y);assert len(zz)==1;maxroot=max(maxroot,abs(zz[0]-rr.unique_Q));qs.append(q);ys.append(y)
        q=qs[0];assert all(np.array_equal(q,qq) for qq in qs);Y=np.array(ys);D=residual(x);maxD=max(maxD,abs(D-D20.loc[key].residual)); c=base['center'];collective=float(g.Q_root.iloc[0]);assert g.Q_root.nunique()==1
        V[(c,key[2],key[3])]=(base,q,Y,x,collective)
        # Profile on exact piecewise-affine knots within the root envelope, padded by 2 Q.
        lo=max(q[0],x.min()-2);hi=min(q[-1],x.max()+2);knots=np.unique(np.r_[lo,q[(q>lo)&(q<hi)],hi,x,collective]);knots=knots[(knots>=q[0])&(knots<=q[-1])]
        for k in knots:
            y=interp(q,Y,k);E.append(dict(base,Q=k,inside_root_envelope=bool(x.min()<=k<=x.max()),primitive_residual=float(W@y),primitive_l1=float(abs(W*y).sum()),**{f'P{i+1}':y[i] for i in range(4)}))
        # Exact effective secants (truth-conditioned). Factorial decomposition anchored at common Q.
        for aname,anchor in [('collective',collective),('mean',x.mean()),('median',np.median(x)),('collective_minus_2',collective-2),('collective_plus_2',collective+2)]:
            if not q[0]<anchor<q[-1]:continue
            y=interp(q,Y,anchor);den=anchor-x; row=dict(base,anchor_kind=aname,anchor=anchor,D=D,raw_primitive_residual=float(W@y))
            if np.any(abs(den)<1e-10): A.append(dict(row,status='ANCHOR_NEAR_ROOT'));continue
            s=y/den
            if np.any(abs(s)<1e-30):A.append(dict(row,status='ZERO_SECANT'));continue
            yp=y-W*(W@y)/WW;yr=y-yp
            for ref,sb in [('arithmetic',s.mean()),('median',np.median(s)),('harmonic',4/np.sum(1/s) if abs(np.sum(1/s))>1e-30 else 0)]:
                if abs(sb)<1e-30:A.append(dict(row,reference=ref,status='ZERO_REFERENCE'));continue
                direct=-float(W@yr)/sb;response=-float(W@(yp/s));interaction=-float(W@(yr*(1/s-1/sb)));total=direct+response+interaction;maxsplit=max(maxsplit,abs(D-total));denom=abs(direct)+abs(response)+abs(interaction)
                A.append(dict(row,reference=ref,status='OK',reference_slope=sb,direct=direct,response=response,interaction=interaction,total=total,direct_share=abs(direct)/denom if denom else np.nan,response_share=abs(response)/denom if denom else np.nan,interaction_share=abs(interaction)/denom if denom else np.nan,compensation=1-abs(total)/denom if denom else np.nan,dominant=['direct','response','interaction'][np.argmax(abs(np.array([direct,response,interaction])))]))
        # Exact profile intervention: remove w-direction in raw or slope-normalized coordinates.
        variants=[('raw',np.ones(4))]
        for h in [1,2,4,8]:
            s=slope(q,Y,collective,h)
            if s is not None and np.all(abs(s)>1e-30):variants.append((f'normalized_h{h}',s))
        for name,s in variants:
            Z=Y/s[:,None];Zp=project(Z);err=float(np.max(abs(W@Zp)))/max(float(np.max(abs(Z))),1e-300);maxproj=max(maxproj,err)
            for i,y in enumerate(Zp):
                zz=roots(q,y);F.append(dict(base,variant=name,i=i+1,root_candidates=len(zz),candidate_roots=';'.join(map(str,zz)),truth=x[i],projected_root=zz[0] if len(zz)==1 else np.nan))
            zlist=[roots(q,y) for y in Zp];valid=all(len(z)==1 for z in zlist);z=np.array([v[0] for v in zlist]) if valid else None
            U.append(dict(base,variant=name,status='UNIQUE' if valid else 'NON_UNIQUE',D=D,projected_D=residual(z) if valid else np.nan,removed_D=D-residual(z) if valid else np.nan,projected_span=np.ptp(z) if valid else np.nan,truth_span=np.ptp(x),same_order=bool(np.array_equal(np.argsort(z),np.argsort(x))) if valid else False,relative_projection_error=err))
    # Strict within-target-window profile holdout; neighbor transfer uses rank roles and all neighbor profiles.
    HOUT=[]
    for (c,h,m),(base,q,Y,x,collective) in sorted(V.items()):
        if (c-1,h,m) not in V or (c+1,h,m) not in V:continue
        for i in range(4):
            keep=np.arange(4)!=i;anchor=float(np.median(x[keep]));s=slope(q,Y[keep],anchor,2);row=dict(base,held_i=i+1,truth=x[i],anchor=anchor)
            neighbors=[]
            for cc in [c-1,c+1]:
                _,qn,Yn,xn,_=V[(cc,h,m)];an=float(np.median(xn[keep]));sn=slope(qn,Yn[keep],an,2);neighbors.append((qn,Yn,an,sn))
            if s is None or any(n[3] is None for n in neighbors) or abs(s.mean())<1e-30 or any(abs(n[3].mean())<1e-30 for n in neighbors):continue
            # Compare baseline and correction on exactly the same common Q support.
            shifts=[anchor-n[2] for n in neighbors];lo=max([q[0]]+[n[0][0]+d for n,d in zip(neighbors,shifts)]);hi=min([q[-1]]+[n[0][-1]+d for n,d in zip(neighbors,shifts)]); assert lo<hi
            knots=np.unique(np.concatenate([q]+[n[0]+d for n,d in zip(neighbors,shifts)]+[np.array([lo,hi])]));knots=knots[(knots>=lo)&(knots<=hi)];basep=-(W[keep]@Y[keep])/W[i];basevals=np.interp(knots,q,basep)
            vals=[np.interp(knots-d,n[0],W@n[1])*s.mean()/n[3].mean() for n,d in zip(neighbors,shifts)];correction=(vals[0]+vals[1])/(2*W[i])
            for model,predY in [('BASELINE',basevals),('NEIGHBOR_PROFILE_TRANSFER',basevals+correction)]:
                zz=roots(knots,predY); rec=dict(row,model=model,root_candidates=len(zz),candidate_roots=';'.join(map(str,zz)),support_lo=lo,support_hi=hi,status='UNIQUE' if len(zz)==1 else 'NON_UNIQUE')
                if len(zz)==1:rec.update(stats(zz[0],x,i))
                HOUT.append(rec)
            old=H.loc[tuple(base[k] for k in KEY)+(i+1,)];z=roots(q,basep)
            if old.status=='UNIQUE' and len(z)==1:maxhold=max(maxhold,abs(z[0]-old.predicted))
    assert len(V)==j20['four_root_windows']==64 and maxroot<1e-8 and maxD<1e-8 and maxsplit<1e-8 and maxproj<1e-12 and maxhold<1e-8
    A,F,E,U,HOUT=map(pd.DataFrame,[A,F,E,U,HOUT]); good=A[A.status=='OK'];S=good.groupby(['center','anchor_kind','reference']).agg(windows=('D','size'),direct_median=('direct','median'),response_median=('response','median'),interaction_median=('interaction','median'),direct_share_median=('direct_share','median'),response_share_median=('response_share','median'),interaction_share_median=('interaction_share','median'),compensation_median=('compensation','median')).reset_index();G=U.groupby(['center','variant']).agg(windows=('D','size'),unique=('projected_D','count'),same_order=('same_order','sum'),projected_D_abs_median=('projected_D',lambda x:x.abs().median()),removed_D_abs_median=('removed_D',lambda x:x.abs().median()),truth_D_abs_median=('D',lambda x:x.abs().median())).reset_index();HS=HOUT.groupby(['center','model']).agg(tests=('status','size'),unique=('predicted','count'),correct=('all_orders','sum'),median_abs_error=('abs_error','median')).reset_index()
    for name,df in [('anchor_factorial',A),('anchor_summary',S),('profile_residual_knots',E),('projection_roots',F),('projection_budget',U),('projection_summary',G),('neighbor_profile_holdout',HOUT),('neighbor_holdout_summary',HS)]:df.to_csv(out/(name+'.csv'),index=False)
    (out/'kappa_postselection.csv').write_bytes(b20['kappa_postselection.csv']);report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',parent_manifests={'v8':m8,'v18':m18,'v20':m20},hashes_verified={'v8':len(h8),'v18':len(h18),'v20':len(h20)},windows=len(V),anchor_rows=len(A),anchor_valid=len(good),projection_windows=len(U),projection_unique=int((U.status=='UNIQUE').sum()),profile_knots=len(E),holdout_rows=len(HOUT),errors=dict(root_replay=maxroot,residual_replay=maxD,factorial_budget=maxsplit,projection_relative=maxproj,parent_holdout=maxhold),python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Inherited nominal affine primitives and collective-root segments; width 8 only; no physical time or new solver data','Factorial split uses true roots and Euclidean projection; reference slope and anchor choices are conventions, not causal attribution','Profile projection is a diagnostic intervention, not solver-admissible perturbation; slopes estimated at collective root from all four primitives','Isolated sign-crossing counts do not exclude tangencies or zero intervals; nonunique roots retained','Neighbor transfer excludes target primitive at target center but uses neighboring rank roles and inherited support; correlated windows; no independent validation; same common support for baseline and transfer','Kappa copied unchanged, postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2));print(S[(S.center==12)&(S.reference=='arithmetic')].to_string(index=False));print(G[G.center==12].to_string(index=False));print(HS.to_string(index=False),flush=True)
if __name__=='__main__':main()
