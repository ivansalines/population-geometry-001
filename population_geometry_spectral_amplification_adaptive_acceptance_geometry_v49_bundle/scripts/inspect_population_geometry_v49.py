#!/usr/bin/env python3
"""Static paired-trial and tangent amplification audit. No relaxation loop is called."""
import argparse, csv, gzip, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh_tridiagonal
import variational_reference_v48 as v48
ROOT=Path(__file__).resolve().parents[1]
EPS=1e-15

def sha(x): return hashlib.sha256(x).hexdigest()
def authenticate():
    p=ROOT/'inputs/parent_v48_sendback.zip'; q=ROOT/'inputs/reference_v43a_sendback.zip'
    with zipfile.ZipFile(p) as z, zipfile.ZipFile(q) as zz:
        sm=next(n for n in z.namelist() if n.endswith('/SOURCE_SHA256.txt'))
        s2=next(n for n in zz.namelist() if n.endswith('/SOURCE_SHA256.txt'))
        om='population_geometry_v48/output_sha256.txt'; o2='population_geometry_v43a/output_sha256.txt'
        counts=[v48.verify(z,sm),v48.verify(z,om),v48.verify(zz,s2),v48.verify(zz,o2)]
        source=(ROOT/'inputs/toroid_solver_rigorous_par.py').read_bytes()
        assert source==z.read(sm.rsplit('/',1)[0]+'/inputs/toroid_solver_rigorous_par.py')
        assert source==zz.read(s2.rsplit('/',1)[0]+'/scripts/toroid_solver_rigorous_par.py')
        parent=pd.read_csv(io.BytesIO(z.read('population_geometry_v48/single_trial_attribution.csv')))
        return dict(v48_source_verified=counts[0],v48_output_verified=counts[1],v43a_source_verified=counts[2],v43a_output_verified=counts[3],v48_manifest_sha256=sha(z.read(om)),v43a_manifest_sha256=sha(zz.read(o2)),solver_sha256=sha(source)),parent

def spectrum(m):
    # W^(1/2)(-L_R)W^(-1/2), exact symmetric radial tridiagonal.
    half=(m.R[1:]+m.R[:-1])/2/m.dR**2
    diag=np.zeros(m.NR); diag[:-1]+=half/m.R[:-1];diag[1:]+=half/m.R[1:]
    off=-half/np.sqrt(m.R[:-1]*m.R[1:])
    er=eigh_tridiagonal(diag,off,eigvals_only=True)
    ez=4*np.sin(np.pi*np.arange(m.NZ)/(2*m.NZ))**2/m.dZ**2
    r,z=float(er[-1]),float(ez[-1]); j=r+z
    return dict(grid=m.NR,dR=m.dR,dZ=m.dZ,lambda_R_max=r,lambda_Z_max=z,lambda_joint_max=j,dt_R=2/r,dt_Z=2/z,dt_joint=2/j)

def force(m,r):
    g=m.functional_derivative(r); lam=m.compute_lambda(r,g)
    return -g+lam*r,g,lam

def mapped(m,r,q,dt,F):
    raw=r+dt*F; clipped=m.tiny_floor(raw); result=m.normalize_to_Q(clipped,q)
    return result,raw,clipped

def tangent(m,r,q,dt,v,F,g,lam,baseout,raw,clipped):
    # derivative of lambda quotient and floor + sphere retraction, at fixed target Q.
    H=-m.laplacian_axisym_conservative(v)+(m.n**2/m.RR**2+m.m2-2*m.g*r+3*m.h*r*r)*v
    dl=(v48.ip(m,v,g)+v48.ip(m,r,H)-2*lam*v48.ip(m,r,v))/q
    dF=-H+lam*v+dl*r
    u=v+dt*dF
    masked=np.where(raw>EPS,u,0.)
    return np.sqrt(q/m.compute_Q(clipped))*v48.project(m,baseout,masked)

def wave(m,field):
    N=m.NR; rr=(-1.)**np.arange(N)[:,None]; zz=(-1.)**np.arange(N)[None,:]
    return {'axial_checkerboard':zz,'radial_checkerboard':rr,'joint_checkerboard':rr*zz,'axial_low':np.cos(2*np.pi*(np.arange(N)+.5)/N)[None,:],'axial_mid':np.cos(np.pi*(N//2)*(np.arange(N)+.5)/N)[None,:]}[field]

def signs(m,r,t):
    return m.compute_energy(t)<=m.compute_energy(r),v48.ec(m,t)<=v48.ec(m,r)

def audit_trials(m,parent,full):
    rows=[]; spectra=[]; checks=[]
    parent_lookup={(int(x.grid),int(x.Winding),int(x.target_Q),x.field,float(x.amplitude),float(x.dt)):x for x in parent.itertuples()}
    for N in ([100,200,400] if full else [100,400]):
        v48.grid(m,N); sp=spectrum(m); spectra.append(sp)
        for W,Q in ([(1,200),(2,789),(4,216),(4,1269)] if full else [(1,200),(4,216)]):
            m.n=W; base=m.normalize_to_Q(m.tiny_floor(m.gaussian_ring()),Q); F,g,lam=force(m,base)
            fields=['axial_low','axial_mid','axial_checkerboard','radial_checkerboard','joint_checkerboard'] if full else ['axial_checkerboard','radial_checkerboard','joint_checkerboard']
            dts=[1e-7,1e-5,1e-4,5e-4,8e-4,1e-3,1.2e-3,1.5e-3,2e-3,5e-3] if full else [1e-7,5e-4,8e-4,1e-3,1.2e-3,1.5e-3,2e-3,5e-3]
            for dt in dts:
                bout,raw,clipped=mapped(m,base,Q,dt,F); ba,bc=signs(m,base,bout)
                for field in fields:
                    w=wave(m,field); v=v48.project(m,base,base*w); vn=v48.norm(m,v); Jv=tangent(m,base,Q,dt,v,F,g,lam,bout,raw,clipped)
                    Gt=v48.norm(m,Jv)/vn; signed=v48.ip(m,v,Jv)/vn**2; orth=np.sqrt(max(0,Gt**2-signed**2)); rho_tan=abs(v48.ip(m,bout,Jv))/(v48.norm(m,bout)*max(v48.norm(m,Jv),1e-300))
                    # Symmetric FD checks; actual floor mask may change around the base.
                    if dt in (1e-7,1.5e-3):
                        ep=1e-6; rp=m.normalize_to_Q(base+ep*v,Q); rm=m.normalize_to_Q(base-ep*v,Q)
                        tp,rap,_=mapped(m,rp,Q,dt,force(m,rp)[0]); tm,ram,_=mapped(m,rm,Q,dt,force(m,rm)[0]); fd=(tp-tm)/(2*ep)
                        err=v48.norm(m,fd-Jv)/max(v48.norm(m,Jv),1e-300)
                        changed=int(np.count_nonzero((rap>EPS)!=(ram>EPS)))
                        checks.append(dict(grid=N,Winding=W,Q=Q,field=field,dt=dt,relative_FD_error=err,mask_changes=changed,tangent_residual=rho_tan))
                        if changed==0: assert err<1e-5, (N,W,field,dt,err)
                    for amp in ([1e-6,1e-4,1e-3,1e-2,5e-2] if full else [1e-4,1e-2]):
                        r=m.normalize_to_Q(m.tiny_floor(base*(1+amp*w)),Q); f,gc,l=force(m,r)
                        t,rt,ct=mapped(m,r,Q,dt,f); sep=r-base; outsep=t-bout; s=v48.norm(m,sep); G=v48.norm(m,outsep)/s
                        ad,ac=signs(m,r,t); dE=m.compute_energy(t)-m.compute_energy(r); dc=v48.ec(m,t)-v48.ec(m,r)
                        key=(N,W,Q,field,amp,dt); old=parent_lookup.get(key); match=old is not None
                        if match:
                            assert ad==bool(old.accepted_diagnostic) and ac==bool(old.accepted_conservative),key
                        # signed difference in actual paired updates, including cross-mode leakage.
                        gain=v48.ip(m,sep,outsep)/s**2
                        rows.append(dict(grid=N,Winding=W,Q=Q,field=field,amplitude=amp,dt=dt,mu_R=dt/m.dR**2,mu_Z=dt/m.dZ**2,dt_over_diffusion_R=dt/sp['dt_R'],dt_over_diffusion_Z=dt/sp['dt_Z'],dt_over_diffusion_joint=dt/sp['dt_joint'],G_pair=G,G_tangent=Gt,signed_tangent_gain=signed,tangent_orthogonal_gain=orth,signed_pair_gain=gain,pair_orthogonal_gain=np.sqrt(max(0,G**2-gain**2)),base_diag_accept=ba,base_cons_accept=bc,diag_accept=ad,cons_accept=ac,delta_E_diag=dE,delta_E_cons=dc,amplified_pair=G>1+1e-8,amplified_tangent=Gt>1+1e-8,triple=ad and not ac and G>1+1e-8,triple_both_diag=ba and ad and not ac and G>1+1e-8,parent_replay_match=match,floor_nodes=int(np.count_nonzero(rt<EPS)),Q_relative_error=abs(m.compute_Q(t)-Q)/Q))
        print('Completed static grid',N,flush=True)
    return pd.DataFrame(rows),pd.DataFrame(spectra),pd.DataFrame(checks)

def historical(m,sp):
    # Exact clocks, no archived field spectrum. Use diffusion-only thresholds as labels.
    rows=[]; bins=[]; raw_rows=[]
    with zipfile.ZipFile(ROOT/'inputs/reference_v43a_sendback.zip') as z:
        for Q in (216,1269):
            root=f'population_geometry_v43a/ledgers/W4_Q{Q}'
            meta=json.loads(z.read(root+'.json')); b=z.read(root+'.csv.gz'); assert sha(b)==meta['ledger_sha256']
            d=pd.read_csv(io.BytesIO(gzip.decompress(b))); d=d[d.attempt_index>0].copy()
            assert len(d)==meta['attempt_count'] and int(d.accepted.sum())==meta['accepted_count']
            d['nominal']=Q*d.force_pre**2*d.dt_used
            a=d[d.accepted==1].copy(); initial=float(pd.read_csv(io.BytesIO(gzip.decompress(b)),nrows=1).energy.iloc[0]); a['loss']=np.r_[initial,a.energy.to_numpy()[:-1]]-a.energy.to_numpy(); a['D']=a.loss/a.nominal; a['low_D']=a.D<.5
            assert (a.loss>=0).all() and (a.nominal>0).all()
            for name in ['joint','R','Z']:
                threshold=float(sp['dt_'+name]); high=a.dt_used>threshold; allhi=d.dt_used>threshold; low=a.low_D
                for label,mask in [('all',np.ones(len(a),dtype=bool)),('above',high),('at_or_below',~high)]:
                    x=a[mask]; rows.append(dict(Winding=4,Q=Q,reference=name,dt_threshold=threshold,group=label,accepted=len(x),accepted_fraction=len(x)/len(a),low_D=int(x.low_D.sum()),low_D_fraction=float(x.low_D.mean()) if len(x) else np.nan,nominal_share=x.nominal.sum()/a.nominal.sum(),actual_share=x.loss.sum()/a.loss.sum(),time_share=x.dt_used.sum()/a.dt_used.sum(),defect_share=(x.nominal.sum()-x.loss.sum())/(a.nominal.sum()-a.loss.sum()),low_D_nominal_share=x.loc[x.low_D,'nominal'].sum()/a.loc[low,'nominal'].sum(),all_attempts=int(allhi.sum()) if label=='above' else int((~allhi).sum()) if label=='at_or_below' else len(d),rejected=int(((d.accepted==0)&allhi).sum()) if label=='above' else int(((d.accepted==0)&~allhi).sum()) if label=='at_or_below' else int((d.accepted==0).sum())))
            # Fixed dimensionless bins, not tuned to defects; include empty bins.
            edges=[0,.25,.5,.75,1,1.25,1.5,2,4,10,np.inf]; k=np.searchsorted(edges,a.dt_used/sp['dt_R'],side='left')-1
            for i,(l,h) in enumerate(zip(edges[:-1],edges[1:])):
                x=a[k==i]; bins.append(dict(Q=Q,ratio_low=l,ratio_high=h,count=len(x),low_D_count=int(x.low_D.sum()),nominal_share=x.nominal.sum()/a.nominal.sum(),loss_share=x.loss.sum()/a.loss.sum(),median_D=float(x.D.median()) if len(x) else np.nan,median_force_pre=float(x.force_pre.median()) if len(x) else np.nan))
            raw_rows.append(dict(Q=Q,accepted=len(a),rejected=int((d.accepted==0).sum()),time=float(a.dt_used.sum()),min_dt=float(a.dt_used.min()),max_dt=float(a.dt_used.max()),nominal_loss=float(a.nominal.sum()),actual_loss=float(a.loss.sum()),low_D_count=int(a.low_D.sum())))
    return pd.DataFrame(rows),pd.DataFrame(bins),pd.DataFrame(raw_rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out-dir',required=True); p.add_argument('--full',action='store_true'); a=p.parse_args(); out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    auth,parent=authenticate(); m=v48.load(); trial,sp,checks=audit_trials(m,parent,a.full)
    hist,bins,led=historical(m,sp[sp.grid==400].iloc[0]); groups=trial.groupby(['grid','field']).agg(trials=('G_pair','size'),amplified_pair=('amplified_pair','sum'),amplified_tangent=('amplified_tangent','sum'),triple=('triple','sum'),triple_both_diag=('triple_both_diag','sum'),max_G_pair=('G_pair','max'),max_G_tangent=('G_tangent','max')).reset_index()
    frames={'paired_trials.csv':trial,'diffusion_spectrum.csv':sp,'tangent_checks.csv':checks,'trial_groups.csv':groups,'historical_thresholds.csv':hist,'historical_dt_bins.csv':bins,'ledger_summary.csv':led}
    for name,f in frames.items(): f.to_csv(out/name,index=False)
    info=dict(classification='STATIC_NUMERICAL_DIAGNOSTIC_ONLY',scope='isolated paired and tangent trials; historical scalar ledger overlay; no integration',**auth,full=a.full,trial_rows=len(trial),parent_replayed=int(trial.parent_replay_match.sum()),triple=int(trial.triple.sum()),triple_both_diag=int(trial.triple_both_diag.sum()),tangent_checks=len(checks),mask_change_checks=int((checks.mask_changes>0).sum()),max_fd_error_fixed_mask=float(checks.loc[checks.mask_changes==0,'relative_FD_error'].max()),max_Q_relative_error=float(trial.Q_relative_error.max()),historical_accepted=int(led.accepted.sum()),historical_rejected=int(led.rejected.sum()),limitations=['Pure diffusion spectral thresholds exclude potential, constraint and floor; they are not stability thresholds of the complete nonlinear update.','Paired gain compares two independent hypothetical single trials at equal dt, not an accepted trajectory; tangent gain is the directional derivative at the smooth Gaussian base, not an operator norm.','Energy acceptance compares actual direct energy; floor is nonsmooth and finite differences can straddle mask changes.','Ledger overlay uses scalar dt and force only; no spatial fields, no historical spectral attribution or causal inference.','No physical time or proof of a bottleneck mechanism.'])
    for name in ['run_report.json','scientific_summary.json']: (out/name).write_text(json.dumps(info,indent=2)+'\n')
    (out/'SCIENTIFIC_REPORT.md').write_text('# Spectral amplification and adaptive acceptance\n\n'+'\n'.join(f'- {k}: {v}' for k,v in info.items() if k!='limitations')+'\n\n## Limitations\n'+'\n'.join('- '+x for x in info['limitations'])+'\n')
    (out/'csv_dictionary.json').write_bytes((ROOT/'csv_dictionary.json').read_bytes())
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(12,4.6)); sel=trial[(trial.grid==400)&(trial.Winding==1)&(trial.amplitude==.01)]
    for field,x in sel.groupby('field'):
        ax[0].plot(x.dt,x.G_pair,'o-',label=field); ax[0].plot(x.dt,x.G_tangent,'--',alpha=.5); y=x[x.triple];ax[0].scatter(y.dt,y.G_pair,s=80,facecolors='none',edgecolors='k')
    ax[0].axhline(1,color='gray',ls=':');ax[0].set(xscale='log',xlabel='Trial dt',ylabel='Gain',title='Paired gain (solid), tangent gain (dashed)');ax[0].legend(fontsize=7)
    for Q,x in bins.groupby('Q'):
        y=x[x['count']>0];ax[1].plot(y.ratio_high,y.low_D_count/y['count'],'o-',label=f'W4 Q{Q}')
    ax[1].axvline(1,color='gray',ls=':');ax[1].set(xlabel='Upper bin edge: dt / radial diffusion limit',ylabel='Fraction with D < 0.5',title='Historical accepted steps (scalar overlay)');ax[1].legend();fig.tight_layout();fig.savefig(out/'spectral_acceptance_geometry.png',dpi=150);plt.close(fig)
    (out/'output_sha256.txt').write_text(''.join(f'{sha(x.read_bytes())}  {x.name}\n' for x in sorted(out.iterdir()) if x.is_file() and x.name!='output_sha256.txt'))
    print(json.dumps(info,indent=2))
if __name__=='__main__':main()
