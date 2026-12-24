#!/usr/bin/env python3
"""Population geometry v2: descriptive discrete diagnostics, not a physical certificate."""
import argparse, hashlib, io, json, os, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter, maximum_filter

FIELDS=['geom_branch','geom_component','geom_status','Winding','Numberline_Q','Type','E','geom_E_Q','geom_E_W','geom_E_QQ','geom_E_WW','geom_E_WQ']
def sha(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def read_parent(path):
    z=zipfile.ZipFile(str(path)) if path.is_file() else None
    def op(name): return z.open(name) if z else (path/name).open('rb')
    with op('run_report.json') as f: r=json.load(f)
    names=['points_all.csv.gz','components.csv.gz']
    for name in names:
        with op(name) as f: actual=sha(f)
        if actual!=r['output_sha256'][name]: raise ValueError('Parent hash mismatch: '+name)
    with op(names[0]) as f: d=pd.read_csv(f,compression='gzip',usecols=FIELDS)
    if len(d)!=r['rows']: raise ValueError('Parent row count mismatch')
    if z: z.close()
    return d,r

def derivatives(e,mask,h,s):
    # Full square support, no skipped gaps, no cross-class or cross-component samples.
    valid=minimum_filter(mask.astype(np.uint8),size=2*s+1,mode='constant',cval=0).astype(bool)
    w,q=np.where(valid); c=e[w,q]; a=float(s); b=h*s
    wm=e[w-s,q]; wp=e[w+s,q]; qm=e[w,q-s]; qp=e[w,q+s]
    return w,q,np.column_stack([(wp-wm)/(2*a),(qp-qm)/(2*b),(wp-2*c+wm)/a**2,(qp-2*c+qm)/b**2,(e[w+s,q+s]-e[w+s,q-s]-e[w-s,q+s]+e[w-s,q-s])/(4*a*b)])

def geometry(d,scale):
    sw,sq,se=scale; fw,fq,fww,fqq,fwq=(d*np.array([sw/se,sq/se,sw**2/se,sq**2/se,sw*sq/se])).T
    L=np.sqrt(1+fw*fw+fq*fq); det=fww*fqq-fwq*fwq
    H=((1+fq*fq)*fww-2*fw*fq*fwq+(1+fw*fw)*fqq)/(2*L**3); K=det/L**4
    return H,K,det

def crossing(q,y):
    out=[]
    for i in range(len(q)-1):
        if q[i+1]-q[i]>1.000001: continue
        if y[i]==0: out.append(float(q[i]))
        elif np.sign(y[i])!=np.sign(y[i+1]) and y[i+1]!=0: out.append(float(q[i]-y[i]*(q[i+1]-q[i])/(y[i+1]-y[i])))
    if len(q) and y[-1]==0: out.append(float(q[-1]))
    return out

def save(out,name,rows):
    pd.DataFrame(rows).to_csv(str(out/name),index=False)

def self_test():
    w,q=np.mgrid[0:11,0:15]; e=2*w*w-3*q*q+4*w*q+7*q; mask=np.ones(e.shape,bool)
    for s in (1,2,4):
        i,j,d=derivatives(e,mask,1.,s); assert len(i)>0
        assert np.allclose(d[:,2:],[4,-6,4]); assert np.all(geometry(d,[1,1,1])[1]<0)
        assert np.all(geometry(d,[3,7,2])[1]<0)
    mask[5,7]=False; i,j,d=derivatives(e,mask,1.,2); assert not np.any((abs(i-5)<=2)&(abs(j-7)<=2))
    assert crossing(np.array([1.,2.,4.,5.]),np.array([-1.,1.,-1.,1.]))==[1.5,4.5]
    print('SELF TEST PASS: quadratic Hessian, positive rescaling, no gap bridging, crossings')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--parent',default='population_geometry_v1'); p.add_argument('--out-dir',default='population_geometry_v2'); p.add_argument('--strides',default='1,2,4,8'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    self_test()
    if a.self_test: return
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    d,r=read_parent(Path(a.parent)); h=float(r['arguments']['q_step']); origin=float(r['arguments']['q_origin'])
    if h!=1.: raise ValueError('This audit explicitly requires the unit Q grid of v1')
    scales=np.array(r['axis_divisors_W_Q_E'],float); strides=sorted(set(int(x) for x in a.strides.split(',')))
    if not strides or min(strides)<1 or 1 not in strides: raise ValueError('Positive strides including 1 required')
    d=d[(d.geom_status=='eligible')&np.isfinite(d.E)].copy(); conv=d[d.Type=='Converged'];
    if conv.empty: raise ValueError('No Converged points')
    # Choose the largest connected converged component without using geometry or kappa.
    counts=conv.groupby(['geom_branch','geom_component']).size(); branch,component=counts.idxmax(); g=conv[(conv.geom_branch==branch)&(conv.geom_component==component)].copy()
    w0=int(g.Winding.min()); q0=int(round(g.Numberline_Q.min()-origin)); w=g.Winding.to_numpy(int)-w0; q=np.rint(g.Numberline_Q.to_numpy()-origin).astype(int)-q0
    shape=(w.max()+1,q.max()+1); e=np.full(shape,np.nan); mask=np.zeros(shape,bool); e[w,q]=g.E; mask[w,q]=True
    if mask.sum()!=len(g): raise ValueError('Duplicate component keys')
    summaries=[]; st=[]; met=[]; markers=[]; comparisons=[]; align=[]; held=[]; sep=[]; drift=[]; all_fields=[]
    metrics=[('raw',np.ones(3)),('v1_minmax',scales)]
    # Predeclared relative scale perturbations, not tuned to kappa or marker locations.
    for fw in (.5,1.,2.):
        for fq in (.5,1.,2.):
            for fe in (.5,1.,2.):
                if (fw,fq,fe)!=(1.,1.,1.): metrics.append(('minmax_%g_%g_%g'%(fw,fq,fe),scales*np.array([fw,fq,fe])))
    for s in strides:
        i,j,D=derivatives(e,mask,h,s); W=i+w0; Q=j+q0+origin
        if not len(i): continue
        frame=pd.DataFrame(dict(W=W,Q=Q,stride=s,E_W=D[:,0],E_Q=D[:,1],E_WW=D[:,2],E_QQ=D[:,3],E_WQ=D[:,4])); all_fields.append(frame)
        det=D[:,2]*D[:,3]-D[:,4]**2
        summaries.append(dict(stride=s,n=len(i),E_QQ_negative=int((D[:,3]<0).sum()),E_WW_positive=int((D[:,2]>0).sum()),E_WQ_positive=int((D[:,4]>0).sum()),det_negative=int((det<0).sum())))
        if s==1:
            old=g.set_index(['Winding','Numberline_Q']).reindex(pd.MultiIndex.from_arrays([W,Q]))
            cols=['geom_E_W','geom_E_Q','geom_E_WW','geom_E_QQ','geom_E_WQ']; delta=D-old[cols].to_numpy(float)
            if not np.isfinite(delta).all(): raise ValueError('Parent stencil coverage mismatch')
            for k,c in enumerate(cols): st.append(dict(field=c,max_abs_error=float(abs(delta[:,k]).max())))
        for name,scale in metrics:
            H,K,dd=geometry(D,scale)
            met.append(dict(stride=s,metric=name,scale_W=scale[0],scale_Q=scale[1],scale_E=scale[2],n=len(i),sign_K_mismatches=int((np.sign(K)!=np.sign(det)).sum()),H_positive=int((H>0).sum()),H_negative=int((H<0).sum())))
            for n in np.unique(W):
                ix=np.flatnonzero(W==n); x=Q[ix]; k=K[ix]; hh=H[ix]; ixsort=np.argsort(x); x=x[ixsort]; k=k[ixsort]; hh=hh[ixsort]; m=int(np.argmax(abs(k)))
                candidates=[('abs_K_max',float(x[m]),bool(m==0 or m==len(x)-1))]+[('H_zero',v,False) for v in crossing(x,hh)]
                for kind,pos,bound in candidates:
                    markers.append(dict(stride=s,metric=name,W=int(n),Q=pos,kind=kind,boundary=bound,support_min=float(x.min()),support_max=float(x.max()),support_n=len(x)))
                    # Constant kappa has no spatial locus; compare each variable candidate with it.
                    for formula,c in [('11_12',11./12),('4pi',(4*np.pi-1)/(4*np.pi))]:
                        v=c*10*n/pos; dist=abs(v-1./6); baseline=abs(c*10*n/x-1./6)
                        comparisons.append(dict(stride=s,metric=name,W=int(n),Q=pos,kind=kind,formula=formula,kappa=v,abs_delta=dist,within_support_percentile=float(np.mean(baseline<=dist)),reference_crossing_Q=60*c*n,boundary=bound))
        # Alignment using fixed common support; discovery on alternating W, validation on the others.
        for lo,hi in [(3,17),(5,15),(8,16),(10,17)]:
            # Boundary W=17 may have no symmetric W stencil: report unavailable rather than substitute.
            ns=np.arange(lo,hi+1); available=set(W.tolist())
            # Longitudinal-only stencils preserve W=17 without requiring transverse support.
            m=minimum_filter(mask.astype(np.uint8),size=(1,2*s+1),mode='constant',cval=0).astype(bool); u,v=np.where(m)
            vals=(e[u,v+s]-2*e[u,v]+e[u,v-s])/(s*h)**2
            table=pd.DataFrame(dict(W=u+w0,Q=v+q0+origin,value=vals)).pivot(index='Q',columns='W',values='value').reindex(columns=ns).dropna()
            if len(table)<10: continue
            arr=table.to_numpy(); train=arr[:,::2]; test=arr[:,1::2]
            def dispersion(x): return np.ptp(x,axis=1)/np.maximum(np.mean(abs(x),axis=1),1e-300)
            dt=dispersion(train); dv=dispersion(test); da=dispersion(arr); best=int(np.argmin(dt)); best_all=int(np.argmin(da))
            held.append(dict(stride=s,W_min=lo,W_max=hi,n_Q=len(table),Q_train_min=float(table.index[best]),train_dispersion=float(dt[best]),heldout_dispersion=float(dv[best]),heldout_percentile=float(np.mean(dv<=dv[best])),Q_all_min=float(table.index[best_all]),all_min_dispersion=float(da[best_all]),Q_heldout_min=float(table.index[np.argmin(dv)])))
            for z,qt in enumerate(table.index): align.append(dict(stride=s,W_min=lo,W_max=hi,Q=qt,dispersion_all=da[z],dispersion_train=dt[z],dispersion_holdout=dv[z]))
            # Compare an affine-in-Q inter-rib difference to a constant difference, using blocked Q holdout.
            if s==1:
                xx=table.index.to_numpy(float); x=(xx-xx.mean())/max(np.ptp(xx),1.); qi=np.rint(xx-origin).astype(int)-q0; base=e[lo-w0,qi]; tr=(np.arange(len(xx))//20)%2==0; te=~tr
                if not te.any(): continue
                for n in ns[1:]:
                    y=e[n-w0,qi]-base; co=np.polyfit(x[tr],y[tr],1); pred=np.polyval(co,x[te]); ref=y[tr].mean(); res=y[te]-pred
                    sep.append(dict(W_min=lo,W_max=hi,W=int(n),reference_W=lo,n_train=int(tr.sum()),n_test=int(te.sum()),rmse_affine=float(np.sqrt(np.mean(res**2))),rmse_constant=float(np.sqrt(np.mean((y[te]-ref)**2))),max_abs_affine=float(abs(res).max()),difference_span=float(np.ptp(y))))
    # Compare identical metric/point support across stride; not a convergence order claim.
    unit=all_fields[0]
    for frame in all_fields[1:]:
        m=unit.merge(frame,on=['W','Q'],suffixes=('_1','_s'))
        for field in ['E_QQ','E_WW','E_WQ']:
            x=m[field+'_1'].to_numpy(); y=m[field+'_s'].to_numpy(); diff=abs(y-x)
            if len(x): drift.append(dict(stride=int(frame.stride.iloc[0]),field=field,n=len(x),median_abs_difference=float(np.median(diff)),max_abs_difference=float(diff.max()),sign_mismatches=int((np.sign(x)!=np.sign(y)).sum())))
    for name,rows in [('structure.csv',summaries),('parent_replay.csv',st),('metric_sweep.csv',met),('geometry_markers.csv',markers),('kappa_comparison.csv',comparisons),('alignment_profiles.csv',align),('alignment_holdout.csv',held),('separability_holdout.csv',sep),('stride_sensitivity.csv',drift)]: save(out,name,rows)
    pd.concat(all_fields,ignore_index=True).to_csv(str(out/'stencil_fields.csv.gz'),index=False,compression='gzip')
    d.groupby('Type').E.agg(['count','min','max','median']).to_csv(str(out/'population_energy_by_type.csv'))
    # Plots use already computed CSV results, and do not enter any selection.
    try:
        import plotly.graph_objects as go
        fig=go.Figure()
        for (s,lo,hi),b in pd.DataFrame(align).groupby(['stride','W_min','W_max']):
            fig.add_trace(go.Scatter(x=b.Q,y=b.dispersion_all,name='h=%s W%s-%s'%(s,lo,hi)))
        fig.update_layout(title='Longitudinal curvature alignment on common support',xaxis_title='Q',yaxis_title='Relative range (max-min)/mean abs'); fig.write_html(str(out/'alignment.html'))
        plot='created'
    except ImportError: plot='plotly not installed; CSV unaffected'
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',parent_points_sha256=r['output_sha256']['points_all.csv.gz'],parent_rows=r['rows'],component=int(component),branch=int(branch),component_rows=len(g),strides=strides,metrics=len(metrics),selection='largest Converged component; kappa evaluated after geometric markers',python=sys.version,numpy=np.__version__,pandas=pd.__version__,plot=plot,limitations=['positive diagonal coordinate scaling only; no physical metric inferred','fixed Q unit grid; winding remains discrete','no dynamical kappa counterfactual or solver restart','holdout winding split is deterministic and descriptive, not independent samples','nonconverged energies are solver diagnostics only','marker proximity percentile is descriptive, not a p-value; no fitted kappa'])
    with open(str(out/'run_report.json'),'w') as f: json.dump(report,f,indent=2)
    with open(str(out/'output_sha256.txt'),'w') as f:
        for path in sorted(out.iterdir()):
            if path.is_file() and path.name!='output_sha256.txt':
                with path.open('rb') as inp: f.write(sha(inp)+'  '+path.name+'\n')
    print(json.dumps(report,indent=2)); print(pd.DataFrame(summaries).to_string(index=False)); print(pd.DataFrame(held).to_string(index=False))
if __name__=='__main__': main()
