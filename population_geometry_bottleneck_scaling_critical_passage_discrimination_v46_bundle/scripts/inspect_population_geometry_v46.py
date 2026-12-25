#!/usr/bin/env python3
"""Read-only bottleneck analysis of authenticated v45 outputs. No solver imports."""
import argparse, hashlib, io, json, math, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
KEY=['Winding','Numberline_Q']
PEAKS={1:200,2:789}
ANCHORS={1:.935,2:.82}
WIDTHS=(.01,.02,.05)

def sha(b): return hashlib.sha256(b).hexdigest()
def verify(z, prefix, manifest):
    m=z.read(prefix+manifest); rows=m.decode().splitlines(); count=0
    for line in rows:
        h,name=line.split(maxsplit=1); name=name.lstrip('*'); name=name.removeprefix('./')
        if sha(z.read(prefix+name))!=h: raise ValueError('hash mismatch '+name)
        count+=1
    return count,sha(m)
def read(z,name): return pd.read_csv(io.BytesIO(z.read('population_geometry_v45/'+name)),compression='gzip' if name.endswith('.gz') else None)
def fit(q,y,model,qc=None):
    q=np.asarray(q,float); y=np.asarray(y,float); ly=np.log(y)
    if model=='exp_Q': x=q-q.max(); slope,offset=np.polyfit(x,ly,1); pred=lambda a:offset+slope*(np.asarray(a)-q.max()); power=np.nan
    else:
        x=np.log(qc-q)
        if model=='power_free': slope,offset=np.polyfit(x,ly,1); power=-slope
        elif model=='log_growth':
            # log residence = log A + log log(1 + span/delta); span fixed at 15 Q units
            x=np.log(np.log1p(15/(qc-q))); slope=1.; offset=np.mean(ly-x); power=np.nan
        else: power={'power_half':.5,'power_one':1.}[model]; slope=-power; offset=np.mean(ly-slope*x)
        pred=(lambda a:offset+np.log(np.log1p(15/(qc-np.asarray(a))))) if model=='log_growth' else (lambda a:offset+slope*np.log(qc-np.asarray(a)))
    return pred,power,float(np.sqrt(np.mean((pred(q)-ly)**2)))
def test():
    q=np.arange(186,201); y=8*(200.5-q)**(-.5)
    f,p,r=fit(q,y,'power_free',200.5); assert abs(p-.5)<1e-12 and r<1e-12
    f,p,r=fit(q,y,'power_half',200.5); assert r<1e-12
    assert abs(np.exp(f([200]))[0]/y[-1]-1)<1e-12
    assert ratio_bounds(10,12,2,4)==(2.5,6.)
    print('V46 SELF TEST PASS: synthetic known exponent, fixed exponent, prediction, positive interval division')
def ratio_bounds(a,b,c,d): return (a/d if d>0 else np.nan,b/c if c>0 else np.nan)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out-dir',required=True); a=ap.parse_args(); test(); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    parent=ROOT/'inputs/parent_v45_sendback.zip'; expected=(ROOT/'inputs/parent_sha256.txt').read_text().split()[0]
    if sha(parent.read_bytes())!=expected: raise ValueError('parent ZIP hash mismatch')
    with zipfile.ZipFile(parent) as z:
        root=next(n[:-len('SOURCE_SHA256.txt')] for n in z.namelist() if n.count('/')==1 and n.endswith('/SOURCE_SHA256.txt'))
        ns,hs=verify(z,root,'SOURCE_SHA256.txt'); no,ho=verify(z,'population_geometry_v45/','output_sha256.txt')
        d=read(z,'dominant_windows.csv'); windows=read(z,'window_residence.csv.gz'); inv=read(z,'log_inventory.csv'); stages=read(z,'stage_residence.csv'); samples=read(z,'historical_samples.csv.gz')
    assert len(inv)==863 and inv.status.eq('Converged').sum()==719
    assert not inv.duplicated(KEY).any()
    print('Authenticated parent:',ns,'source;',no,'output files;',len(samples),'sample rows')
    d=d[(d['mode']=='historical')&(d.criterion=='step')]; windows=windows[windows['mode']=='historical']; rows=[]; force_rows=[]; fitrows=[]; preds=[]; summary=[]
    for w,peak in PEAKS.items():
        for width in WIDTHS:
            # Final 15 consecutive converged Q, with anchored selection fixed retrospectively at peak center.
            win=windows[(windows.Winding==w)&np.isclose(windows.width,width)&windows.Numberline_Q.between(peak-14,peak)]
            for choice in ['dominant_step','fixed_anchor']:
                if choice=='dominant_step': s=d[(d.Winding==w)&np.isclose(d.width,width)&d.Numberline_Q.between(peak-14,peak)].copy()
                else:
                    s=win.assign(_dist=abs(win.p_center-ANCHORS[w])).sort_values(['Numberline_Q','_dist','p_start']).drop_duplicates('Numberline_Q').drop(columns='_dist')
                s=s.sort_values('Numberline_Q'); assert list(s.Numberline_Q)==list(range(peak-14,peak+1))
                for _,r in s.iterrows():
                    rec={k:r[k] for k in KEY+['width','p_start','p_end','p_center','step_est','step_lo','step_hi','T_est','T_lo','T_hi']}; rec.update(choice=choice,delta_Q_last=peak-r.Numberline_Q,dt_effective_est=r.T_est/r.step_est)
                    rows.append(rec)
                for metric in ['step_est','T_est']:
                    for n in [8,12,15]:
                        b=s.tail(n); q=b.Numberline_Q.to_numpy(); y=b[metric].to_numpy()
                        for hold in [0,1,3]:
                            qt,yt=(q,y) if hold==0 else (q[:-hold],y[:-hold]); qh,yh=(np.array([]),np.array([])) if hold==0 else (q[-hold:],y[-hold:])
                            for model in ['exp_Q','power_half','power_one','power_free','log_growth']:
                                offsets=[None] if model=='exp_Q' else [.05,.1,.25,.5,.75,1.,2.,5.]
                                for off in offsets:
                                    qc=None if off is None else peak+off
                                    f,p,r=fit(qt,yt,model,qc); err=f(qh)-np.log(yh) if hold else np.array([])
                                    key=dict(Winding=w,width=width,choice=choice,metric=metric,n_points=n,holdout=hold,model=model,Qc=qc,offset_Q=off,exponent=p,train_log_rmse=r,holdout_log_rmse=float(np.sqrt(np.mean(err**2))) if hold else np.nan,endpoint_pred_ratio=float(np.exp(err[-1])) if hold else np.nan)
                                    fitrows.append(key)
                                    if n==15 and hold==3 and width==.01 and choice=='fixed_anchor' and metric=='step_est':
                                        for qq,yy,ee in zip(qh,yh,err): preds.append({**key,'Q_test':qq,'observed':yy,'predicted':yy*np.exp(ee)})
        # Raw sample force/clock check for same fixed 1%-wide band, including sample alignment caveat.
        ss=pd.DataFrame(rows); ss=ss[(ss.Winding==w)&(ss.choice=='fixed_anchor')&np.isclose(ss.width,.01)]
        for q,g in samples[(samples.Winding==w)&samples.Numberline_Q.between(peak-14,peak)].groupby('Numberline_Q'):
            g=g.sort_values('k'); r=ss[ss.Numberline_Q==q].iloc[0]; p=(g.E.iloc[0]-g.E)/(g.E.iloc[0]-g.E.iloc[-1]); x=g[(p>=r.p_start)&(p<=r.p_end)&g.F.notna()]; assert len(x)>0
            force_rows.append(dict(Winding=w,Numberline_Q=q,p_start=r.p_start,p_end=r.p_end,sample_count=len(x),F_min=x.F.min(),F_p10=x.F.quantile(.1),F_median=x.F.median(),F_max=x.F.max(),dt_report_median=x.dt.median(),dt_report_p10=x.dt.quantile(.1),dt_report_p90=x.dt.quantile(.9),step_est=r.step_est,T_est=r.T_est,dt_effective_est=r.dt_effective_est,energy_drop=(g.E.iloc[0]-g.E.iloc[-1])*(r.p_end-r.p_start),energy_rate_est=(g.E.iloc[0]-g.E.iloc[-1])*(r.p_end-r.p_start)/r.T_est))
        f=pd.DataFrame(force_rows); f=f[f.Winding==w].sort_values('Numberline_Q'); first,last=ss.iloc[0],ss.iloc[-1]; slope,inter=np.polyfit(f.Numberline_Q,f.F_min,1); aF,bF=np.polyfit(np.log(f.F_min),np.log(f.step_est),1)
        st=inv[(inv.Winding==w)&inv.Numberline_Q.between(peak,peak+1)].sort_values('Numberline_Q')
        summary.append(dict(Winding=w,Q_first=int(first.Numberline_Q),Q_peak=peak,next_status=str(st.iloc[-1].status),step_growth=last.step_est/first.step_est,step_growth_lower=last.step_lo/first.step_hi,time_growth=last.T_est/first.T_est,time_growth_lower=last.T_lo/first.T_hi,dt_effective_span_ratio=ss.dt_effective_est.max()/ss.dt_effective_est.min(),F_min_drop=f.F_min.iloc[0]/f.F_min.iloc[-1],F_linear_zero_Q=-inter/slope,F_residence_log_exponent=-aF,window_start=float(first.p_start),window_end=float(first.p_end)))
    frames={'bottleneck_profiles':pd.DataFrame(rows),'scaling_fits':pd.DataFrame(fitrows),'heldout_predictions':pd.DataFrame(preds),'force_clock_controls':pd.DataFrame(force_rows),'edge_summary':pd.DataFrame(summary)}
    # Stiffness records are last-observed only; no normalization by a non-equilibrium endpoint.
    frames['stiffness_controls']=inv[(inv.status!='Converged') & inv.Winding.isin(PEAKS)][KEY+['status','last_step','samples','archive_match','sha256','source_max_steps_exceeded']].copy()
    for name,df in frames.items(): df.to_csv(out/(name+'.csv'),index=False)
    fits=frames['scaling_fits']; primary=fits[(fits.width==.01)&(fits.choice=='fixed_anchor')&(fits.metric=='step_est')&(fits.n_points==15)&(fits.holdout==3)&((fits.offset_Q==.5)|(fits.model=='exp_Q'))]
    primary.to_csv(out/'primary_holdout.csv',index=False)
    # Choose Qc from training residual only, within each model family. Never optimize on held-out points.
    candidates=fits[(fits.width==.01)&(fits.choice=='fixed_anchor')&(fits.metric=='step_est')&(fits.n_points==15)&(fits.holdout==3)]
    selected=candidates.sort_values('train_log_rmse').groupby(['Winding','model'],sort=False).head(1)
    selected.to_csv(out/'training_selected_holdout.csv',index=False)
    force_predictions=[]
    for w,g in frames['force_clock_controls'].groupby('Winding'):
        g=g.sort_values('Numberline_Q'); q=g.Numberline_Q.to_numpy(); y=g.step_est.to_numpy()
        for hold in [1,3]:
            for fmetric in ['F_min','F_p10','F_median']:
                slope,inter=np.polyfit(q[:-hold],g[fmetric].to_numpy()[:-hold],1); qc=-inter/slope if slope<0 else np.nan
                for model in ['power_half','power_free','power_one']:
                    valid=bool(np.isfinite(qc) and qc>q.max()); row=dict(Winding=int(w),holdout=hold,force_metric=fmetric,force_zero_Q=qc,model=model,valid=valid,exponent=np.nan,train_log_rmse=np.nan,holdout_log_rmse=np.nan,endpoint_pred_ratio=np.nan)
                    if valid:
                        fun,power,err=fit(q[:-hold],y[:-hold],model,qc); errors=fun(q[-hold:])-np.log(y[-hold:]); row.update(exponent=power,train_log_rmse=err,holdout_log_rmse=float(np.sqrt(np.mean(errors**2))),endpoint_pred_ratio=float(np.exp(errors[-1])))
                    force_predictions.append(row)
    pd.DataFrame(force_predictions).to_csv(out/'force_zero_holdout.csv',index=False)
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for i,w in enumerate(PEAKS):
        f=frames['force_clock_controls']; f=f[f.Winding==w]; ax[i,0].semilogy(f.Numberline_Q,f.step_est,'o-',label='fixed 1% energy window'); ax[i,0].set(ylabel='Accepted updates',xlabel='Q',title=f'W{w}: residence'); ax[i,0].legend(); ax[i,1].semilogy(f.Numberline_Q,f.F_min,'o-',label='sampled minimum');ax[i,1].semilogy(f.Numberline_Q,f.F_median,'s--',label='sampled median'); ax[i,1].set(ylabel='Relative force norm',xlabel='Q',title=f'W{w}: force in same window');ax[i,1].legend()
    fig.savefig(out/'bottleneck_scaling.png',dpi=150);plt.close(fig)
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',scope='derived_v45_outputs_no_solver',parent_source_verified=ns,parent_outputs_verified=no,parent_source_manifest_sha256=hs,parent_output_manifest_sha256=ho,parent_zip_sha256=expected,profile_rows=len(rows),fit_rows=len(fitrows),force_control_rows=len(force_rows),stiffness_controls=len(frames['stiffness_controls']),edge_summaries=summary,limitations=['Critical Q values are hypothetical, not observed; next stiffness status does not establish a bifurcation.','Final 15 points and energy anchors selected retrospectively from v45; holdouts test regression, not independent discovery.','Time reconstruction calibrated only on W4; conditional bounds and point estimates are distinct.','Sampled pre-update F is paired with post-update E; its minimum is not a continuous minimum or spectral eigenvalue.','No physical time, metastability, bifurcation or gate causality established.'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n'); (out/'scientific_summary.json').write_text(json.dumps({'edge_summaries':summary,'primary_holdout':json.loads(primary.to_json(orient='records')),'training_selected_holdout':json.loads(selected.to_json(orient='records')),'force_zero_holdout':json.loads(pd.DataFrame(force_predictions).to_json(orient='records')),'limitations':report['limitations']},indent=2)+'\n')
    lines=['# v46 — Bottleneck scaling audit','',f'Parent authenticated: {ns} source and {no} output entries. No solver used.','']
    for s in summary: lines.append(f"- W{s['Winding']}: fixed-window steps grow {s['step_growth']:.5g}x; sampled minimum force falls {s['F_min_drop']:.5g}x; reconstructed effective step span ratio {s['dt_effective_span_ratio']:.5g}. Conditional time-growth lower bound {s['time_growth_lower']:.5g}.")
    lines+=['','## Force-zero holdout (sampled minimum, half-power)']
    for r in force_predictions:
        if r['force_metric']=='F_min' and r['model']=='power_half': lines.append(f"- W{r['Winding']}, held out {r['holdout']}: training-only force zero Q={r['force_zero_Q']:.6f}; endpoint prediction/observed={r['endpoint_pred_ratio']:.6f}; heldout log RMSE={r['holdout_log_rmse']:.6f}.")
    lines+=['','## Limits']+['- '+v for v in report['limitations']];(out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(lines)+'\n')
    # Dictionary supplied as immutable documentation; copy into outputs.
    (out/'csv_dictionary.json').write_bytes((ROOT/'csv_dictionary.json').read_bytes())
    files=sorted(p for p in out.iterdir() if p.is_file() and p.name!='output_sha256.txt'); (out/'output_sha256.txt').write_text(''.join(f'{sha(p.read_bytes())}  {p.name}\n' for p in files)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
