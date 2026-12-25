import argparse,zipfile,hashlib,pandas as pd,numpy as np
a=argparse.ArgumentParser();a.add_argument("sendback_zip");args=a.parse_args()
z=zipfile.ZipFile(args.sendback_zip);p='population_geometry_v37/'; b=[n.rsplit('/',1)[0]+'/' for n in z.namelist() if n.endswith('/SOURCE_SHA256.txt')][0]
for base,man in [(p,'output_sha256.txt'),(b,'SOURCE_SHA256.txt')]:
 lines=z.read(base+man).decode().splitlines();bad=[]
 for l in lines:
  h,n=l.split(maxsplit=1); f=hashlib.sha256();
  with z.open(base+n.removeprefix('./')) as q:
   for block in iter(lambda:q.read(1<<20),b''):f.update(block)
  if f.hexdigest()!=h:bad.append(n)
 print(man,len(lines),bad,flush=True)
def df(n,**kw):return pd.read_csv(z.open(p+n+'.csv'),**kw)
f=df('front_summary');f=f[f.witness.isna()];print('nominal totals',f[['ridge','lost','gained','vacated_no_crossing','boundary_endpoints']].sum());print('reverse',df('reverse_controls').iloc[:,-2:].max());print('checks',len(df('parent_count_checks')), (df('parent_count_checks').parent_count==df('parent_count_checks')['count']).all());print('roots',df('root_replay').iloc[:,-2:].value_counts());print('boundary',df('boundary_replay').groupby('h').boundary_normal_max.max());
s=df('square_events');s=s[s.witness.isna()];print('lost',s[s.from_status=='ridge'].to_status.value_counts());print('gain',s[s.to_status=='ridge'].from_status.value_counts());a=s[(s.alpha==1)&(s.h==1)&(s.r==1)&(s.W==13)&(s.from_status=='ridge')&s.t_to.between(.6,.75)];print(a.groupby('t_to').Q.agg(['count','min','median','max']).to_string());print('front',f[(f.alpha==1)&(f.h==1)&(f.r==1)&f.t.isin([.6,.625,.65,.675,.7,.725,.75])].to_string(index=False));
tr=df('track_overlap');tr=tr[tr.witness.isna()];print('track no prior near',len(tr[(tr.t>0)&(tr.previous_adjacent_tracks==0)]),'of',len(tr[tr.t>0]));
# read only needed rows chunks
frames=[]
for q in df('reopening_probe',chunksize=250000):
 mask=q.witness.isna()&(q.alpha==1)&(q.h==1)&(q.r==1)&(q.W==13)&(q.kind=='vacated_no_crossing')&q.loss_t.between(.6,.7)
 frames.append(q[mask])
r=pd.concat(frames);r['age']=r.elapsed_t.round(5);print('reopening age',r[r.age.isin([0,.0025,.005,.01,.025,.05,.1,.2])].groupby('age').agg(n=('clearance','size'),clear=('clearance','median'),back=('backward_corner_zero_estimate','median')).to_string());
