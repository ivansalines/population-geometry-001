"""Opt-in recorder. Integrate manually into the original solver after source review.
Never alter the numerical state or timestep policy. One record per attempted update.
"""
import csv, gzip, hashlib, json, os
from pathlib import Path

def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

class AcceptedStepRecorder:
 def __init__(self, directory, winding, q, *, solver_source, protocol_file, initial_state_file, force_initial, energy_initial, force_gate):
  root=Path(directory);root.mkdir(parents=True,exist_ok=True);stem=f'W{int(winding)}_Q{int(q)}';self.path=root/(stem+'.csv.gz');self.meta=root/(stem+'.json');self.tmp=root/(stem+'.csv.gz.partial')
  if any(p.exists() for p in (self.path,self.meta,self.tmp)):raise FileExistsError(stem)
  self.info=dict(Winding=int(winding),Numberline_Q=int(q),solver_sha256=digest(solver_source),protocol_sha256=digest(protocol_file),initial_state_sha256=digest(initial_state_file),force_gate=float(force_gate),dt_semantics='accepted_update_size')
  self.f=gzip.open(self.tmp,'xt',newline='');self.w=csv.writer(self.f);self.w.writerow(['attempt_index','accepted','dt_used','force_norm','energy']);self.n=0;self.a=0;self.force=float(force_initial);self.energy=float(energy_initial);self.w.writerow([0,0,0,self.force,self.energy])
 def record(self, *, accepted, dt_used, force_norm=None, energy=None):
  # dt_used: actual step applied if accepted, attempted step otherwise; before adaptation.
  if accepted:
   if force_norm is None or energy is None:raise ValueError('accepted state diagnostics required')
   self.force=float(force_norm);self.energy=float(energy);self.a+=1
  self.n+=1;self.w.writerow([self.n,int(bool(accepted)),float(dt_used),self.force,self.energy])
 def finish(self, *, terminal_type, terminal_step, terminal_dt_reported, terminal_force, terminal_energy, step_semantics):
  self.f.close();os.replace(self.tmp,self.path);self.info.update(complete=True,attempt_count=self.n,accepted_count=self.a,terminal_type=terminal_type,terminal_step=int(terminal_step),terminal_dt_reported=float(terminal_dt_reported),terminal_force=float(terminal_force),terminal_energy=float(terminal_energy),step_semantics=step_semantics,ledger_sha256=digest(self.path));self.meta.write_text(json.dumps(self.info,indent=2)+'\n')
 def abort(self):
  self.f.close() # partial file deliberately cannot be consumed as complete
