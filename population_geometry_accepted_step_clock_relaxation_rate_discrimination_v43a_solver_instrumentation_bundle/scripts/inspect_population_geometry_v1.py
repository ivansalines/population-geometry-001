#!/usr/bin/env python3
"""Full-population discrete geometry audit. No solver rerun; inputs are read-only.

All rows are preserved. Derivatives use unique, finite, same-class grid stencils.
Cross-class edges are reported separately; missing neighbors are not transitions.
Kappa references are post-processing comparators, never used to select geometry.
"""
import argparse
import fnmatch
import glob
import hashlib
import json
import logging
import platform
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

LOG = logging.getLogger('population_geometry')
PREFIX = 'geom_'


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-folder', default='.')
    p.add_argument('--pattern', default='summary_winding_{w}_Q*.csv',
                   help='Relative glob with one {w} placeholder; quote wildcards.')
    p.add_argument('--winding-min', type=int, default=1)
    p.add_argument('--winding-max', type=int, default=None)
    p.add_argument('--q-step', type=float, default=1.)
    p.add_argument('--q-origin', type=float, default=0.)
    p.add_argument('--q-tol', type=float, default=1e-7, help='Absolute grid matching tolerance in Q units.')
    p.add_argument('--branch-cols', nargs='*', default=[], help='Columns identifying independent branches/runs, if present.')
    p.add_argument('--norm-mode', choices=['raw','minmax'], default='minmax')
    p.add_argument('--out-dir', default='population_geometry_v1')
    p.add_argument('--no-html', action='store_true')
    p.add_argument('--plot-max-points', type=int, default=0, help='Optional deterministic plot-only limit; 0 = all finite rows.')
    p.add_argument('--self-test', action='store_true')
    return p.parse_args()


def sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def discover(a):
    root = Path(a.data_folder).resolve()
    if a.pattern.count('{w}') != 1 or Path(a.pattern).is_absolute():
        raise ValueError('Pattern must be relative and contain exactly one {w}.')
    rx = re.compile(fnmatch.translate(a.pattern.replace('{w}','WINDINGTOKEN')).replace('WINDINGTOKEN',r'(?P<w>\d+)'))
    files = []
    for name in sorted(glob.glob(str(root/a.pattern.replace('{w}','*')), recursive=True)):
        path = Path(name)
        if not path.is_file():
            continue
        m = rx.fullmatch(path.relative_to(root).as_posix())
        if m is None:
            continue
        w = int(m.group('w'))
        if w >= a.winding_min and (a.winding_max is None or w <= a.winding_max):
            files.append((w,path))
    if not files:
        raise FileNotFoundError(f'No input matched {root/a.pattern}')
    return sorted(files, key=lambda x:(x[0],str(x[1])))


def load(a):
    frames, manifest = [], []
    for w,path in discover(a):
        d = pd.read_csv(path, low_memory=False)
        needed = {'E','Numberline_Q','Type',*a.branch_cols}
        if not needed <= set(d):
            raise ValueError(f'{path}: missing columns {needed-set(d)}')
        if any(c.startswith(PREFIX) for c in d.columns):
            raise ValueError(f'{path}: reserved {PREFIX} prefix already present')
        if 'Winding' in d and not (pd.to_numeric(d.Winding,errors='coerce') == w).all():
            raise ValueError(f'{path}: Winding disagrees with filename')
        d['Winding'] = w
        d[PREFIX+'source'] = str(path.resolve())
        d[PREFIX+'source_row'] = np.arange(len(d))+2  # CSV record number, header counted
        manifest.append({'file':str(path.resolve()),'winding':w,'rows':len(d),'sha256':sha256(path)})
        frames.append(d)
        LOG.info('W=%s: %s rows from %s', w,len(d),path.name)
    return pd.concat(frames,ignore_index=True,sort=False), manifest


def audit(d,a):
    d = d.copy().reset_index(drop=True)
    d[PREFIX+'row_id'] = np.arange(len(d))
    w = pd.to_numeric(d.Winding,errors='coerce').to_numpy(float)
    q = pd.to_numeric(d.Numberline_Q,errors='coerce').to_numpy(float)
    e = pd.to_numeric(d.E,errors='coerce').to_numpy(float)
    t = d.Type.astype('string').str.strip()
    if a.branch_cols:
        bgood = d[a.branch_cols].notna().all(axis=1).to_numpy()
        branch = d.groupby(a.branch_cols,dropna=False,sort=False).ngroup().to_numpy(np.int64)
    else:
        bgood = np.ones(len(d),bool); branch = np.zeros(len(d),np.int64)
    d[PREFIX+'branch'] = branch
    ticks = np.zeros(len(d),np.int64)
    qfinite = np.isfinite(q)
    ticks[qfinite] = np.rint((q[qfinite]-a.q_origin)/a.q_step).astype(np.int64)
    grid = qfinite & (np.abs(q-(a.q_origin+a.q_step*ticks))<=a.q_tol)
    grid &= np.isfinite(w) & (w==np.rint(w)) & bgood
    d[PREFIX+'q_tick'] = pd.array(np.where(grid,ticks,np.nan),dtype='Int64')
    keys = pd.DataFrame({'b':branch,'w':w,'q':ticks})
    dup = np.zeros(len(d),bool)
    dup[grid] = keys.loc[grid].duplicated(keep=False).to_numpy()
    status = np.full(len(d),'eligible',object)
    status[~np.isfinite(e)] = 'nonfinite_E'
    status[(t.isna() | t.eq('').fillna(False)).to_numpy(bool)] = 'missing_Type'
    status[~grid] = 'off_grid_or_missing_branch'
    status[dup] = 'ambiguous_duplicate_key'
    d[PREFIX+'status'] = status
    ids = np.flatnonzero(status=='eligible')
    if len(ids)==0:
        raise ValueError('No unique finite classified grid points. Check branch-cols and grid settings.')
    W=w[ids].astype(np.int64); Q=q[ids]; E=e[ids]; T=t.iloc[ids].to_numpy(str); B=branch[ids]; K=ticks[ids]
    N=len(ids)
    index=pd.MultiIndex.from_arrays([B,W,K])
    offsets=[(0,-1),(0,1),(-1,0),(1,0),(-1,-1),(-1,1),(1,-1),(1,1)]
    nb={o:index.get_indexer(pd.MultiIndex.from_arrays([B,W+o[0],K+o[1]])) for o in offsets}
    same={o:(v>=0)&(T[np.maximum(v,0)]==T) for o,v in nb.items()}
    def val(o):
        return np.where(same[o],E[np.maximum(nb[o],0)],np.nan)
    def angle(x,y):
        return np.degrees(np.arctan2(y,x))
    qm,qp,wm,wp=map(val,offsets[:4]); h=a.q_step
    allfinite=np.isfinite(e)&np.isfinite(q)&np.isfinite(w)
    ranges=[max(float(np.ptp(x[allfinite])),1e-12) for x in (w,q,e)]
    sw,sq,se=ranges if a.norm_mode=='minmax' else [1.,1.,1.]
    # Signed changes in direction; atan2 differences avoid arccos cancellation.
    tqm=angle(h,E-qm); tqp=angle(h,qp-E)
    twm=angle(1.,E-wm); twp=angle(1.,wp-E)
    bendq=angle(h/sq,(qp-E)/se)-angle(h/sq,(E-qm)/se)
    bendw=angle(1./sw,(wp-E)/se)-angle(1./sw,(E-wm)/se)
    Eq=(qp-qm)/(2*h); Ew=(wp-wm)/2
    Eqq=(qp-2*E+qm)/h**2; Eww=wp-2*E+wm
    Emix=(val((1,1))-val((1,-1))-val((-1,1))+val((-1,-1)))/(4*h)
    full=np.logical_and.reduce([same[o] for o in offsets]); Emix[~full]=np.nan
    # Scaled graph derivatives, with W and Q as independent coordinates.
    fw=Ew*sw/se; fq=Eq*sq/se
    fww=Eww*sw**2/se; fqq=Eqq*sq**2/se; fwq=Emix*sw*sq/se
    L=np.sqrt(1+fw*fw+fq*fq)
    normals=np.column_stack([-fw/L,-fq/L,1/L])
    H=((1+fq*fq)*fww-2*fw*fq*fwq+(1+fw*fw)*fqq)/(2*L**3)
    G=(fww*fqq-fwq*fwq)/L**4
    delta=np.sqrt(np.maximum(H*H-G,0))
    def normal_turn(o):
        target=normals[np.maximum(nb[o],0)]
        x=np.degrees(np.arctan2(np.linalg.norm(np.cross(normals,target),axis=1),np.sum(normals*target,axis=1)))
        x[~same[o]]=np.nan
        return x
    # Component IDs are computed on the same-class 4-neighbor graph, never on a filled hull.
    ei=[]; ej=[]; edges=[]; cells=[]; markers=[]
    for o,axis,step in [((0,1),'Q',h),((1,0),'W',1.)]:
        v=nb[o]; m=v>=0; ii=np.flatnonzero(m); jj=v[m]; s=same[o][m]
        ei.extend(ii[s]); ej.extend(jj[s])
        diff=E[jj]-E[ii]
        edge=pd.DataFrame({'axis':axis,'row_a':ids[ii],'row_b':ids[jj],'branch':B[ii],
            'W_a':W[ii],'Q_a':Q[ii],'W_b':W[jj],'Q_b':Q[jj],'Type_a':T[ii],'Type_b':T[jj],
            'same_type':s,'delta_E_diagnostic':diff,'slope_same_type':np.where(s,diff/step,np.nan),
            'angle_same_type_deg':np.where(s,angle(step,diff),np.nan)})
        edges.append(edge)
        for name,field in [('mixed_E_WQ',Emix),('signed_bend_Q',bendq),('gaussian_curvature',G)]:
            a0=field[ii]; a1=field[jj]
            mask=s & np.isfinite(a0)&np.isfinite(a1)&(np.sign(a0)*np.sign(a1)<0)
            if mask.any():
                k0=ii[mask]; k1=jj[mask]; frac=-a0[mask]/(a1[mask]-a0[mask])
                markers.append(pd.DataFrame({'kind':'strict_sign_crossing','field':name,'axis':axis,'Type':T[k0], 'branch':B[k0],
                    'W':W[k0]+frac*(W[k1]-W[k0]),'Q':Q[k0]+frac*(Q[k1]-Q[k0]),
                    'row_a':ids[k0],'row_b':ids[k1],'value_a':a0[mask],'value_b':a1[mask]}))
    graph=coo_matrix((np.ones(len(ei),np.int8),(ei,ej)),shape=(N,N)).tocsr()
    nc, comp=connected_components(graph,directed=False)
    corners=[(0,1),(1,0),(1,1)]
    cell_ok=np.logical_and.reduce([same[o] for o in corners]); ii=np.flatnonzero(cell_ok)
    jQ=nb[(0,1)][ii]; jW=nb[(1,0)][ii]; jWQ=nb[(1,1)][ii]
    mixed_cell=(E[jWQ]-E[jW]-E[jQ]+E[ii])/h
    omega=angle(h,E[jWQ]-E[jW])-angle(h,E[jQ]-E[ii])
    cell=pd.DataFrame({'branch':B[ii],'component':comp[ii],'Type':T[ii],'W_mid':W[ii]+.5,'Q_mid':Q[ii]+h/2,
        'row_00':ids[ii],'row_01':ids[jQ],'row_10':ids[jW],'row_11':ids[jWQ],
        'mixed_E_WQ':mixed_cell,'omega_QE_deg':omega})
    fields={'component':comp,'missing_neighbors':sum((nb[o]<0).astype(int) for o in offsets[:4]),
        'class_transition_neighbors':sum(((nb[o]>=0)&~same[o]).astype(int) for o in offsets[:4]),
        'theta_Q_forward_deg':tqp,'theta_Q_backward_deg':tqm,'theta_W_forward_deg':twp,'theta_W_backward_deg':twm,
        'bend_Q_signed_deg':bendq,'bend_W_signed_deg':bendw,'E_Q':Eq,'E_W':Ew,'E_QQ':Eqq,'E_WW':Eww,'E_WQ':Emix,
        'normal_W':normals[:,0],'normal_Q':normals[:,1],'normal_E':normals[:,2],
        'normal_turn_Q_deg':normal_turn((0,1)),'normal_turn_W_deg':normal_turn((1,0)),
        'mean_curvature':H,'gaussian_curvature':G,'principal_max':H+delta,'principal_min':H-delta}
    for name,x in fields.items():
        arr=np.full(len(d),np.nan);arr[ids]=x;d[PREFIX+name]=arr
    ed=pd.concat(edges,ignore_index=True)
    # Classification transitions also include unique grid points whose E is missing.
    # Such edges carry no energy-derived geometry.
    class_ids=np.flatnonzero(grid & ~dup & t.notna().to_numpy() & ~t.eq('').fillna(False).to_numpy(bool))
    cw=w[class_ids].astype(np.int64); ck=ticks[class_ids]; cb=branch[class_ids]
    ct=t.iloc[class_ids].to_numpy(str)
    ci=pd.MultiIndex.from_arrays([cb,cw,ck])
    ce=[]
    for dw,dk,axis in [(0,1,'Q'),(1,0,'W')]:
        target=ci.get_indexer(pd.MultiIndex.from_arrays([cb,cw+dw,ck+dk]))
        ai=np.flatnonzero(target>=0); bi=target[ai]
        keep=ct[ai]!=ct[bi]; ai=ai[keep];bi=bi[keep]
        r0=class_ids[ai];r1=class_ids[bi]
        ce.append(pd.DataFrame({'axis':axis,'branch':cb[ai],'row_a':r0,'row_b':r1,
            'W_a':w[r0],'Q_a':q[r0],'W_b':w[r1],'Q_b':q[r1],
            'Type_a':ct[ai],'Type_b':ct[bi],'both_E_finite':np.isfinite(e[r0])&np.isfinite(e[r1])}))
    class_edges=pd.concat(ce,ignore_index=True)
    valid=d.iloc[ids].copy()
    components=valid.groupby([PREFIX+'branch','Type',PREFIX+'component'],dropna=False).agg(
        n_points=('Winding','size'),W_min=('Winding','min'),W_max=('Winding','max'),Q_min=('Numberline_Q','min'),Q_max=('Numberline_Q','max')).reset_index()
    # Preserve geometry-first candidates: maxima in each connected longitudinal run.
    # Break runs at any missing Q, class change or ambiguous key.
    run=valid[[PREFIX+'row_id',PREFIX+'branch',PREFIX+'q_tick',PREFIX+'component','Winding','Type','Numberline_Q']].copy()
    run=run.sort_values([PREFIX+'branch','Winding',PREFIX+'q_tick'])
    cut=(run[PREFIX+'branch'].ne(run[PREFIX+'branch'].shift()) | run.Winding.ne(run.Winding.shift()) |
         run.Type.ne(run.Type.shift()) | run[PREFIX+'q_tick'].diff().ne(1)).fillna(True)
    run['run_id']=cut.cumsum()
    for name in ['E_WQ','bend_Q_signed_deg','normal_turn_W_deg','gaussian_curvature']:
        f=PREFIX+name; run['score']=d.loc[run[PREFIX+'row_id'],f].abs().to_numpy()
        good=run.dropna(subset=['score'])
        if len(good):
            sel=good.loc[good.groupby('run_id')['score'].idxmax()]
            markers.append(pd.DataFrame({'kind':'run_abs_max','field':name,'axis':'Q','Type':sel.Type,'branch':sel[PREFIX+'branch'],
                'W':sel.Winding,'Q':sel.Numberline_Q,'row_a':sel[PREFIX+'row_id'],'row_b':np.nan,
                'value_a':d.loc[sel[PREFIX+'row_id'],f].to_numpy(),'value_b':np.nan,'run_id':sel.run_id}))
    mark=pd.concat(markers,ignore_index=True) if markers else pd.DataFrame(columns=['kind','field','axis','Type','branch','W','Q','row_a','row_b','value_a','value_b'])
    # A separate, nonselective comparison: historical formulas evaluated AFTER geometry.
    qmark=pd.to_numeric(mark.Q,errors='coerce').to_numpy(float); wmark=pd.to_numeric(mark.W,errors='coerce').to_numpy(float)
    ref=mark[['kind','field','axis','Type','branch','W','Q','row_a','row_b']].copy()
    ratio=np.divide(10*wmark,qmark,out=np.full(len(mark),np.nan),where=qmark>0)
    ref['kappa_reference_constant']=1/6
    ref['kappa_candidate_11_12']=11/12*ratio
    ref['kappa_candidate_4pi']=(4*np.pi-1)/(4*np.pi)*ratio
    ref['candidate_4pi_minus_1over6']=ref.kappa_candidate_4pi-1/6
    ref['candidate_11_12_minus_1over6']=ref.kappa_candidate_11_12-1/6
    # Aggregate without discarding classifications or invalid source rows.
    summary=d.groupby(['Winding','Type'],dropna=False).agg(n_rows=(PREFIX+'row_id','size'),
        eligible=(PREFIX+'status',lambda s:int((s=='eligible').sum())),
        Q_min=('Numberline_Q','min'),Q_max=('Numberline_Q','max'),
        mean_theta_Q=(PREFIX+'theta_Q_forward_deg','mean'),
        mean_abs_bend_Q=(PREFIX+'bend_Q_signed_deg',lambda s:s.abs().mean()),
        mean_E_WQ=(PREFIX+'E_WQ','mean'),n_mixed=(PREFIX+'E_WQ','count')).reset_index()
    meta={'rows':len(d),'eligible':N,'status_counts':d[PREFIX+'status'].value_counts().to_dict(),
          'component_count':int(nc),'edge_count':len(ed),'cross_class_edges_finite_E':int((~ed.same_type).sum()),'classification_transitions':len(class_edges),'same_class_cells':len(cell),
          'centered_3x3_stencils':int(full.sum()),'norm_mode':a.norm_mode,'axis_divisors_W_Q_E':[sw,sq,se],
          'marker_count':len(mark),'winding_values':sorted(map(int,np.unique(w[np.isfinite(w)]))),
          'classification':'NUMERICAL_DIAGNOSTIC_ONLY'}
    return d,ed,cell,components,mark,ref,class_edges,summary,meta


def plot(d,out,a):
    import plotly.graph_objects as go
    import plotly
    x=pd.to_numeric(d.Winding,errors='coerce');y=pd.to_numeric(d.Numberline_Q,errors='coerce');z=pd.to_numeric(d.E,errors='coerce')
    ok=np.isfinite(x)&np.isfinite(y)&np.isfinite(z)
    p=d.loc[ok].copy(); p['Winding']=x[ok];p['Numberline_Q']=y[ok];p['E']=z[ok]
    if a.plot_max_points and len(p)>a.plot_max_points:
        p=p.iloc[np.linspace(0,len(p)-1,a.plot_max_points,dtype=int)]
    metrics=['theta_Q_forward_deg','theta_W_forward_deg','bend_Q_signed_deg','bend_W_signed_deg','E_WQ',
             'normal_turn_Q_deg','normal_turn_W_deg','gaussian_curvature','mean_curvature','principal_max','principal_min']
    groups=list(p.groupby(p.Type.astype('string').fillna('(missing Type)'),sort=True))
    fig=go.Figure()
    for label,g in groups:
        custom=np.column_stack([g[PREFIX+'row_id'],g[PREFIX+'component'],g[PREFIX+'class_transition_neighbors'],
                                g[PREFIX+'theta_Q_forward_deg'],g[PREFIX+'theta_W_forward_deg'],g[PREFIX+'bend_Q_signed_deg'],g[PREFIX+'E_WQ']])
        fig.add_trace(go.Scatter3d(x=g.Winding,y=g.Numberline_Q,z=g.E,name=str(label),mode='markers',
            marker=dict(size=2,opacity=.8),customdata=custom,
            hovertemplate='W=%{x}<br>Q=%{y}<br>E=%{z:.10g}<br>Row=%{customdata[0]}<br>Component=%{customdata[1]}<br>Transition neighbors=%{customdata[2]}<br>Q angle=%{customdata[3]:.8f} deg<br>W angle=%{customdata[4]:.8f} deg<br>Q signed bend=%{customdata[5]:.8f} deg<br>E_WQ=%{customdata[6]:.9g}<extra>%{fullData.name}</extra>'))
    # Explicit categorical colors so switching back resets continuous coloring.
    palette=plotly.colors.qualitative.Plotly
    colors=[palette[i%len(palette)] for i in range(len(groups))]
    for tr,c in zip(fig.data,colors): tr.marker.color=c
    buttons=[dict(label='Classification',method='update',args=[{'marker.color':colors,'marker.coloraxis':[None]*len(groups)}, {'coloraxis.showscale':False,'title':'Full population — classification'}])]
    for m in metrics:
        vv=p[PREFIX+m].to_numpy(float);finite=vv[np.isfinite(vv)]
        if not len(finite): continue
        lo,hi=float(finite.min()),float(finite.max())
        if lo==hi: hi=lo+max(abs(lo)*1e-9,1e-12)
        buttons.append(dict(label=m,method='update',args=[{'marker.color':[g[PREFIX+m].to_numpy(float).tolist() for _,g in groups],
            'marker.coloraxis':['coloraxis']*len(groups)}, {'coloraxis.showscale':True,'coloraxis.cmin':lo,'coloraxis.cmax':hi,
            'coloraxis.colorbar.title.text':m,'title':'Full population — '+m}]))
    fig.update_layout(title='Full population — classification',scene=dict(xaxis_title='Winding',yaxis_title='Numberline_Q',zaxis_title='E',aspectmode='cube'),
        coloraxis=dict(colorscale='Viridis',showscale=False),updatemenus=[dict(buttons=buttons,x=0,y=1.1,xanchor='left')],
        margin=dict(l=0,r=0,b=0,t=90),legend=dict(itemsizing='constant'))
    fig.write_html(out/'population_geometry.html',include_plotlyjs=True)
    # A separate 2D classification map is readable even when E spans large scales.
    f2=go.Figure()
    p2=d.loc[np.isfinite(x)&np.isfinite(y)].copy()
    p2['Winding']=x[p2.index];p2['Numberline_Q']=y[p2.index]
    if a.plot_max_points and len(p2)>a.plot_max_points:
        p2=p2.iloc[np.linspace(0,len(p2)-1,a.plot_max_points,dtype=int)]
    cmap=dict(zip([str(label) for label,_ in groups],colors))
    for i,(label,g) in enumerate(p2.groupby(p2.Type.astype('string').fillna('(missing Type)'),sort=True)):
        c=cmap.get(str(label),palette[i%len(palette)])
        f2.add_trace(go.Scattergl(x=g.Winding,y=g.Numberline_Q,name=str(label),mode='markers',marker=dict(size=3,color=c),
            customdata=g[PREFIX+'row_id'],hovertemplate='W=%{x}<br>Q=%{y}<br>Row=%{customdata}<extra>%{fullData.name}</extra>'))
    f2.update_layout(title='Classification map — all finite W,Q (including missing E)',xaxis_title='Winding',yaxis_title='Numberline_Q')
    f2.write_html(out/'classification_map.html',include_plotlyjs=True)
    return len(p)


def self_test(a):
    import copy
    a=copy.copy(a);a.branch_cols=[];a.q_step=1.;a.q_origin=0.;a.norm_mode='raw'
    w,q=np.meshgrid(np.arange(1,8),np.arange(1,10),indexing='ij');w=w.ravel();q=q.ravel()
    d=pd.DataFrame({'Winding':w,'Numberline_Q':q,'E':2*w*w+3*w*q+4*q*q,'Type':'Converged'})
    d.loc[(d.Winding==1)&(d.Numberline_Q==1),'Type']='Stiffness'
    d=pd.concat([d,d[(d.Winding==7)&(d.Numberline_Q==9)]],ignore_index=True)
    out,ed,cell,comp,mark,ref,class_edges,summary,meta=audit(d,a)
    center=out[(out.Winding==4)&(out.Numberline_Q==5)].iloc[0]
    assert np.isclose(center.geom_E_WQ,3) and np.isclose(center.geom_E_WW,4) and np.isclose(center.geom_E_QQ,8)
    assert np.allclose(cell.mixed_E_WQ,3)
    assert np.isclose(np.linalg.norm(center[['geom_normal_W','geom_normal_Q','geom_normal_E']].to_numpy(float)),1)
    assert np.all(ed.loc[~ed.same_type,'slope_same_type'].isna())
    assert meta['status_counts']['ambiguous_duplicate_key']==2
    assert out.loc[(out.Winding==2)&(out.Numberline_Q==2),'geom_E_WQ'].isna().all()
    assert meta['classification_transitions']==2
    print('SELF-TEST PASS: quadratic derivatives, normals, same-class cells, transition censoring, duplicate censoring')


def main():
    logging.basicConfig(level=logging.INFO,format='%(levelname)s: %(message)s')
    a=args_parser()
    if a.q_step<=0 or not 0<=a.q_tol<a.q_step/2 or a.plot_max_points<0: raise ValueError('Invalid grid/plot settings')
    if a.self_test: self_test(a);return
    out=Path(a.out_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'run_report.json').exists(): raise FileExistsError('Output already contains a run report; use a new --out-dir.')
    d,manifest=load(a)
    result=audit(d,a)
    names=['points_all','edges','cells_same_type','components','geometry_markers','kappa_comparison','classification_transitions','summary_by_winding_type']
    for name,frame in zip(names,result[:-1]):
        frame.to_csv(out/(name+'.csv.gz'),index=False,compression='gzip')
    meta=result[-1];meta.update({'arguments':vars(a),'input_manifest':manifest,'python':platform.python_version(),
        'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'script_sha256':sha256(Path(__file__)),
        'plotted_points':0 if a.no_html else plot(result[0],out,a)})
    meta['output_sha256']={p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='run_report.json'}
    (out/'run_report.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
    print(result[-2].to_string(index=False));print(json.dumps({k:v for k,v in meta.items() if k not in ('input_manifest','output_sha256','arguments')},indent=2))
    LOG.info('Audit complete: %s',out)

if __name__=='__main__': main()
