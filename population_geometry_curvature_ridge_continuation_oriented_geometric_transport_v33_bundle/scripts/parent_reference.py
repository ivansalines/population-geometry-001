#!/usr/bin/env python3
"""Shell-coherence and differential-susceptibility audit, discrete population geometry."""
import argparse, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

def sha(b): return hashlib.sha256(b).hexdigest()


def authenticated(path, anchor, keep):
    p=Path(path); z=zipfile.ZipFile(p) if p.is_file() else None
    try:
        prefix=''
        if z:
            hits=[n for n in z.namelist() if (n==anchor or n.endswith('/'+anchor)) and '/preflight/' not in n]
            if len(hits)!=1: raise ValueError('Missing/ambiguous parent anchor '+anchor)
            prefix=hits[0][:-len(anchor)]
        def read(n): return z.read(prefix+n) if z else (p/n).read_bytes()
        manifest=read('output_sha256.txt'); entries={}; data={}
        for line in manifest.decode().splitlines():
            if not line.strip(): continue
            digest,name=line.split(None,1); name=name.strip()
            if name in entries or Path(name).name!=name: raise ValueError('Unsafe/duplicate manifest entry')
            entries[name]=digest; b=read(name)
            if sha(b)!=digest: raise ValueError('Hash mismatch '+name)
            if name in keep: data[name]=b
        if set(keep)!=set(data): raise ValueError('Required file absent from manifest')
        return data, entries, sha(manifest)
    finally:
        if z: z.close()


def csv(b,gzip=False): return pd.read_csv(io.BytesIO(b),compression='gzip' if gzip else None,float_precision='round_trip')



def roots(q,y,f):
    out=[]; prev=None
    for k,s in enumerate(np.where(y>f,1,np.where(y<-f,-1,0))):
        if k and q[k]-q[k-1]!=1: prev=None
        if not s: continue
        if prev is not None and np.sign(y[prev])!=s:
            i=prev; t=-y[i]/(y[k]-y[i]); out.append((i,k,float(q[i]+t*(q[k]-q[i])),int(s)))
        prev=k
    return out


