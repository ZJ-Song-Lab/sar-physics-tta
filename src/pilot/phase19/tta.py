"""Physics-constrained unsupervised test-time reference calibration.

The detector is frozen. For each proposal, several external-reference normalizations
are generated from disjoint SAR blocks. A scalar center is selected only from the
agreement of predictions across nearby counterfactual reference gains. No boxes or
labels are read during adaptation.
"""
import os,sys,time,csv,json,hashlib
from pathlib import Path
import numpy as np
import torch
from itertools import product
from common import *
from reference import data,scene,anchor,represent
from radiometry import inputs
from sensor import choose_device
import scores

HERE=Path(__file__).resolve().parent
OUT=HERE/'tta'; OUT.mkdir(exist_ok=True)
SPLITS=('new','blind','external','rescaled')
METHODS=('baseline','mean','median','minvar','center')
K=5
Z=torch.tensor([-0.8,-0.4,0.,0.4,0.8])
C=torch.tensor([-0.4,-0.2,0.,0.2,0.4])
def make_center(sample,seed,dev,c):
    p,d,full,ref=sample
    d=d.to(dev); ref=ref.to(dev)
    x,b,v=inputs(p,d,dev)
    amp=x.expm1(); bg=b.expm1()
    g,valid,fall=scene(ref,d)
    g=g.to(dev); a=anchor(seed,dev)
    den=g[:,None,:]*torch.exp(c+Z.to(dev)[None,:,None])
    views=torch.stack([represent(amp,bg,v,q,a) for q in den.unbind(1)],1)
    return views,int(fall.sum())
@torch.inference_mode()
def forward(net,x,d):
    vals=[]
    for xx in x.split(128):
        vals.append(net(xx,d[:len(xx)*x.shape[1]].repeat_interleave(x.shape[1],0)))
    return torch.cat(vals)

def predict(sample,seed,net,dev):
    p,d,full,ref=sample
    d=d.to(dev)
    chunks=[];falls=[]
    for c in C:
        x,fb=make_center(sample,seed,dev,c.to(dev))
        n=len(d); vals=[]
        for j in range(K):
            xx=x[:,j]
            q=torch.cat([net(xx[i:i+64],d[i:i+64]).detach().cpu() for i in range(0,n,64)])
            vals.append(q)
        chunks.append(torch.stack(vals,1)); falls.append(fb)
        del x
        if dev=='cuda': torch.cuda.empty_cache()
    p=torch.stack(chunks,1)
    n,c,k=p.shape[:3]
    med=p.median(2).values
    dispersion=(p-med[:,:,None]).abs().mean((2,3))
    choose=dispersion.argmin(1)
    base=p[:,2,2]
    mean=p.mean((1,2)); median=p.median(2).values.median(1).values
    minvar=p[torch.arange(n),choose].mean(1)
    selected=p[torch.arange(n),choose,2]
    out=dict(baseline=base.numpy(),mean=mean.numpy(),median=median.numpy(),
             minvar=minvar.numpy(),center=selected.numpy())
    return out,int(max(falls) if falls else 0),dispersion.numpy(),choose.numpy()
def run():
    records=[]
    for seed in SEEDS:
        if not fname('nobin',seed).is_file(): raise FileNotFoundError(fname('nobin',seed))
        dev=os.environ.get('TTA_DEVICE','cpu'); net=loadnet('nobin',seed,dev)
        for sp in SPLITS:
            for pol,sample in data(seed,sp):
                full=sample[2].numpy()
                keep=full[:,:,4]>=.05
                assert np.array_equal(full[keep],sample[1].numpy())
                labels=rows('external' if sp=='rescaled' else sp)
                gt=[np.asarray(r['boxes'],float).reshape(-1,4) for r in labels]
                out,fb,disp,choice=predict(sample,seed,net,dev)
                for mode,q in out.items():
                    pred,bad=scores.replace_boxes(full,keep,q,False)
                    ap=scores.score([z[z[:,4]>0] for z in pred],gt)
                    records.append(dict(seed=seed,split=sp,pol=pol,mode=mode,invalid=bad,
                        fallback=fb,center_mean=float(np.mean(choice)),
                        dispersion=float(np.mean(disp)),**ap))
                print(seed,sp,pol,flush=True)
    with (OUT/'all_scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    # summarize VV/VH, then seeds
    grouped={}
    for r in records:
        grouped.setdefault((r['split'],r['mode'],r['seed']),{})[r['pol']]=r
    avg=[]
    for (sp,m,s),z in grouped.items():
        if len(z)!=2:continue
        avg.append(dict(split=sp,mode=m,seed=s,**{a:np.mean([float(z[p][a]) for p in ('vv','vh')]) for a in scores.AP}))
    with (OUT/'averages.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(avg[0]));w.writeheader();w.writerows(avg)
    print('records',len(records),flush=True)
if __name__=='__main__':run()






