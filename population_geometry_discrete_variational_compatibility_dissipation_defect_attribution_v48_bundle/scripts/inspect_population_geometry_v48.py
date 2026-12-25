#!/usr/bin/env python3
"""Static, single-trial variational audit; never calls relaxation or stability routines."""
import argparse, csv, hashlib, importlib.util, io, json, zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def sha(b): return hashlib.sha256(b).hexdigest()
def verify(z, manifest):
    prefix=manifest.rsplit('/',1)[0]+'/'
    rows=z.read(manifest).decode().splitlines()
    for line in rows:
        h,name=line.split(None,1); name=name.removeprefix('./')
        if sha(z.read(prefix+name))!=h: raise ValueError('hash mismatch '+name)
    return len(rows)
def authenticate():
    p=ROOT/'inputs/parent_v47_sendback.zip'
    with zipfile.ZipFile(p) as z:
        sm=next(n for n in z.namelist() if n.endswith('/SOURCE_SHA256.txt'))
        om='population_geometry_v47/output_sha256.txt'
        counts=[verify(z,sm),verify(z,om)]
        z2=zipfile.ZipFile(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('/parent_v46_sendback.zip')))))
        z3=zipfile.ZipFile(io.BytesIO(z2.read(next(n for n in z2.namelist() if n.endswith('/parent_v45_sendback.zip')))))
        orig=z3.read(next(n for n in z3.namelist() if n.endswith('/scripts/toroid_solver_rigorous_par.py')))
        if orig!=(ROOT/'inputs/toroid_solver_rigorous_par.py').read_bytes(): raise ValueError('original solver differs from nested parent')
        return dict(parent_source_verified=counts[0],parent_outputs_verified=counts[1],parent_output_manifest_sha256=sha(z.read(om)),solver_sha256=sha(orig))

def load():
    spec=importlib.util.spec_from_file_location('original_solver',ROOT/'inputs/toroid_solver_rigorous_par.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def grid(m,N):
    m.NR=m.NZ=N; m.R=np.linspace(m.R_min,m.R_max,N); m.Z=np.linspace(-m.Z_max,m.Z_max,N); m.dR=m.R[1]-m.R[0]; m.dZ=m.Z[1]-m.Z[0]; m.RR,m.ZZ=np.meshgrid(m.R,m.Z,indexing='ij')

def ip(m,a,b): return m.integrate_axisym(a*b)
def norm(m,a): return np.sqrt(ip(m,a,a))
def adj_center(m,a,b):
    # W^{-1} D^T W, including actual zero rows at boundary.
    v=np.zeros_like(a); wa=a*m.RR; wb=b*m.RR
    v[2:,:]+=wa[1:-1,:]/(2*m.dR); v[:-2,:]-=wa[1:-1,:]/(2*m.dR)
    v[:,2:]+=wb[:,1:-1]/(2*m.dZ); v[:,:-2]-=wb[:,1:-1]/(2*m.dZ)
    return v/m.RR

def gd(m,r): return adj_center(m,*m.grad_components(r)) + m.n**2*r/m.RR**2+m.dU_drho(r)
def project(m,r,g): return g-r*ip(m,r,g)/ip(m,r,r)
def ec(m,r): return -.5*ip(m,r,m.laplacian_axisym_conservative(r))+m.integrate_axisym(.5*m.n**2*r*r/m.RR**2+m.U_of_rho(r))
def kin(m,r,kind):
    if kind=='cons': return -.5*ip(m,r,m.laplacian_axisym_conservative(r))
    a,b=m.grad_components(r); return .5*(ip(m,a,a)+ip(m,b,b))
def remainder(m,r,s,kind):
    return kin(m,s,kind)+m.integrate_axisym((.5*m.n**2/m.RR**2+.5*m.m2-m.g*r+1.5*m.h*r*r)*s*s+(-m.g/3+m.h*r)*s**3+.25*m.h*s**4)

def static_trial(m,r,dt,gc,gdiag,F):
    q=m.compute_Q(r); nom=dt*ip(m,F,F); raw=r+dt*F
    un=m.normalize_to_Q(raw,q); trial=m.normalize_to_Q(m.tiny_floor(raw),q)
    s=trial-r; a=dt*F; b=un-raw; c=trial-un
    mismatch=ip(m,gdiag-gc,a); renorm=ip(m,gdiag,b); floor=ip(m,gdiag,c)
    remd=remainder(m,r,s,'diag'); remc=remainder(m,r,s,'cons')
    # stable polynomial evaluation of exact diagnostic / conservative energy change
    d=ip(m,gdiag,s)+remd; dc=ip(m,gc,s)+remc
    defect=mismatch+renorm+floor+remd
    direct=m.compute_energy(trial)-m.compute_energy(r); directc=ec(m,trial)-ec(m,r)
    tol=3e-10*max(1,abs(m.compute_energy(r)),abs(ec(m,r)),nom)
    assert abs(d-direct)<tol and abs(dc-directc)<tol
    assert abs(d+nom-defect)<tol
    return dict(dt=dt,Q=q,F_rel=norm(m,F)/np.sqrt(q),nominal_loss=nom,diagnostic_loss=-d,conservative_loss=-dc,diagnostic_ratio=-d/nom,conservative_ratio=-dc/nom,operator_defect=mismatch/nom,normalization_defect=renorm/nom,floor_defect=floor/nom,finite_step_defect=remd/nom,closure_abs=abs(d+nom-defect),direct_energy_error=abs(d-direct),direct_cons_error=abs(dc-directc),floor_nodes=int(np.count_nonzero(raw<1e-15)),Q_rel_error=abs(m.compute_Q(trial)-q)/q,accepted_diagnostic=bool(direct<=0),accepted_conservative=bool(directc<=0),projected_mismatch=norm(m,project(m,r,gdiag-gc))/norm(m,F))

def writecsv(out,name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out-dir',required=True); p.add_argument('--full',action='store_true'); a=p.parse_args(); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    auth=authenticate(); m=load(); trials=[]; modes=[]; checks=[]
    for N in ([100,200,400] if a.full else [100,400]):
        grid(m,N); rng=np.random.default_rng(20261209+N)
        u=rng.normal(size=m.RR.shape); v=rng.normal(size=m.RR.shape)
        Lu=m.laplacian_axisym_conservative(u); Lv=m.laplacian_axisym_conservative(v)
        sym=abs(ip(m,u,Lv)-ip(m,Lu,v))/(norm(m,u)*norm(m,Lv)+norm(m,Lu)*norm(m,v))
        edge=.5*2*np.pi*m.dR*m.dZ*(np.sum((m.R[1:]+m.R[:-1])[:,None]/2*(np.diff(u,axis=0)/m.dR)**2)+np.sum(m.R[:,None]*(np.diff(u,axis=1)/m.dZ)**2))
        edgeerr=abs(kin(m,u,'cons')-edge)/edge
        assert sym<1e-12 and edgeerr<1e-12
        for k in [1,2,N//8,N//4,N//2,N-1,N]:
            v=np.broadcast_to(((-1.)**np.arange(N) if k==N else np.cos(np.pi*k*(np.arange(N)+.5)/N))[None,:],m.RR.shape).copy()
            kc=kin(m,v,'cons'); kd=kin(m,v,'diag'); modes.append(dict(grid=N,mode=k,mode_type='checkerboard' if k==N else 'neumann_cosine',kinetic_diag=kd,kinetic_cons=kc,diag_cons_ratio=kd/kc,rayleigh_cons=2*kc/ip(m,v,v),rayleigh_diag=2*kd/ip(m,v,v)))
            if k==N: assert kd==0 and kc>0
        for W,Q in ([(1,200),(2,789),(4,216),(4,1269)] if a.full else [(1,200),(2,789)]):
            m.n=W; base=m.gaussian_ring(); base=m.normalize_to_Q(m.tiny_floor(base),Q)
            # direction derivative check at smooth field, deterministic arbitrary direction
            r=base; g1=m.functional_derivative(r); g2=gd(m,r); v=project(m,r,rng.normal(size=r.shape)); v*=norm(m,r)/norm(m,v)
            for kind,gx in [('diag',g2),('cons',g1)]:
                fun=m.compute_energy if kind=='diag' else lambda x:ec(m,x)
                eps=1e-5; fd=(fun(r+eps*v)-fun(r-eps*v))/(2*eps); analytic=ip(m,gx,v)
                err=abs(fd-analytic)/max(1,abs(analytic)); assert err<2e-6
                checks.append(dict(grid=N,Winding=W,Q=Q,energy=kind,adjoint_symmetry_residual=sym,edge_energy_relative_error=edgeerr,fd=fd,analytic=analytic,fd_scaled_error=err))
            configs=[('smooth',0,0.)]
            for mode in ['axial_checkerboard','radial_checkerboard','axial_low','axial_mid']:
                for amp in ([1e-6,1e-4,1e-3,1e-2,5e-2] if a.full else [1e-4,1e-2]): configs.append((mode,1,amp))
            for mode,_,amp in configs:
                if mode=='smooth': wave=0.
                elif mode=='axial_checkerboard': wave=(-1.)**np.arange(N)[None,:]
                elif mode=='radial_checkerboard': wave=(-1.)**np.arange(N)[:,None]
                elif mode=='axial_low': wave=np.cos(2*np.pi*(np.arange(N)+.5)/N)[None,:]
                else: wave=np.cos(np.pi*(N//2)*(np.arange(N)+.5)/N)[None,:]
                r=m.normalize_to_Q(m.tiny_floor(base*(1+amp*wave)),Q); gc=m.functional_derivative(r); gdiag=gd(m,r); F=-gc+m.compute_lambda(r,gc)*r
                for dt in ([1e-7,1e-5,1e-4,5e-4,8e-4,1e-3,1.2e-3,1.5e-3,2e-3,5e-3] if a.full else [1e-7,1e-4,8e-4,1e-3,1.5e-3,5e-3]):
                    trials.append(dict(grid=N,Winding=W,target_Q=Q,field=mode,amplitude=amp,**static_trial(m,r,dt,gc,gdiag,F)))
    writecsv(out,'single_trial_attribution.csv',trials); writecsv(out,'mode_response.csv',modes); writecsv(out,'variational_checks.csv',checks)
    summary=dict(classification='STATIC_NUMERICAL_DIAGNOSTIC_ONLY',scope='independent static fields and isolated trial updates; no integration',**auth,full=a.full,trial_rows=len(trials),mode_rows=len(modes),check_rows=len(checks),max_closure_abs=max(x['closure_abs'] for x in trials),max_Q_rel_error=max(x['Q_rel_error'] for x in trials),max_fd_scaled_error=max(x['fd_scaled_error'] for x in checks),accept_diag_reject_cons=sum(x['accepted_diagnostic'] and not x['accepted_conservative'] for x in trials),accept_cons_reject_diag=sum(x['accepted_conservative'] and not x['accepted_diagnostic'] for x in trials),limitations=['Synthetic fields are not archived bottleneck states.','No retrospective attribution of individual historical updates.','Single trials do not establish dynamics or physical time.','Signed defect terms can cancel; no percentage attribution from absolute values.','Acceptance flags use original direct energy comparisons; near roundoff stable polynomial and direct signs may differ.'])
    (out/'scientific_summary.json').write_text(json.dumps(summary,indent=2)+'\n'); (out/'run_report.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4.2))
    for N in sorted({x['grid'] for x in modes}):
        a1=[x for x in modes if x['grid']==N and x['mode_type']=='neumann_cosine']; ax[0].plot([x['mode']/N for x in a1],[x['diag_cons_ratio'] for x in a1],'o-',label=str(N))
    ax[0].set(xlabel='Mode index / grid size',ylabel='Centered / conservative kinetic energy',title='Spectral sensitivity'); ax[0].legend(title='Grid')
    for field in ['smooth','axial_checkerboard','axial_mid']:
        aa=[x for x in trials if x['grid']==400 and x['Winding']==1 and x['field']==field and (x['amplitude']==.01 or field=='smooth')]; ax[1].plot([x['dt'] for x in aa],[x['diagnostic_ratio'] for x in aa],'o-',label=field)
    ax[1].axhline(1,color='gray',ls='--'); ax[1].axhline(0,color='gray',ls=':'); ax[1].set(xscale='log',xlabel='Isolated trial dt',ylabel='Observed / nominal loss',title='W1 Q200 synthetic ring, 400²'); ax[1].legend(); fig.tight_layout(); fig.savefig(out/'variational_compatibility.png',dpi=150); plt.close(fig)
    (out/'SCIENTIFIC_REPORT.md').write_text('# Static variational compatibility audit\n\n'+ '\n'.join(f'- {k}: {v}' for k,v in summary.items() if k!='limitations')+'\n\n## Limitations\n'+'\n'.join('- '+x for x in summary['limitations'])+'\n')
    (out/'csv_dictionary.json').write_bytes((ROOT/'csv_dictionary.json').read_bytes())
    (out/'output_sha256.txt').write_text(''.join(f'{sha(x.read_bytes())}  {x.name}\n' for x in sorted(out.iterdir()) if x.is_file() and x.name!='output_sha256.txt'))
if __name__=='__main__': main()
