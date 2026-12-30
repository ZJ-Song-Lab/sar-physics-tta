"""Ablate the number and range of reference-gain counterfactual views."""
import os,csv
from pathlib import Path
import numpy as np,torch
from common import *
from reference import data,scene,anchor,represent
from radiometry import inputs
import scores

OUT=HERE/'tta';OUT.mkdir(exist_ok=True)
CONFIGS={
 'single':([0.0],[0.0]),
 'z3':([0.0],[-0.4,0.0,0.4]),
 'cz3':([-0.2,0.0,0.2],[-0.4,0.0,0.4]),
 'cz5':([-0.4,-0.2,0.0,0.2,0.4],[-0.8,-0.4,0.0,0.4,0.8]),
}
def make_center(sample,seed,dev,c,zs):
    p,d,full,ref=sample;d=d.to(dev);ref=ref.to(dev);x,b,v=inputs(p,d,dev)
    amp=x.expm1();bg=b.expm1();g,valid,fall=scene(ref,d);g=g.to(dev);a=anchor(seed,dev)
    den=g[:,None,:]*torch.exp(c+torch.tensor(zs,device=dev)[None,:,None])
    views=torch.stack([represent(amp,bg,v,q,a) for q in den.unbind(1)],1)
    return views,int(fall.sum())
@torch.inference_mode()
def predict(sample,seed,net,dev,cs,zs):
    p,d,full,ref=sample;d=d.to(dev);allv=[];fallback=0
    for c in cs:
        x,fb=make_center(sample,seed,dev,torch.tensor(c,device=dev),zs);fallback=max(fallback,fb)
        vals=[]
        for j in range(len(zs)):
            xx=x[:,j]; vals.append(torch.cat([net(xx[i:i+64],d[i:i+64]).cpu() for i in range(0,len(d),64)]))
        allv.append(torch.stack(vals,1));del x
        if dev=='cuda':torch.cuda.empty_cache()
    p=torch.stack(allv,1)
    return p.mean((1,2)).numpy(),fallback
def run():
    dev=os.environ.get('TTA_DEVICE','cuda');records=[]
    for seed in SEEDS:
        net=loadnet('nobin',seed,dev)
        for sp in ('new','blind','external','rescaled'):
            labels=rows('external' if sp=='rescaled' else sp);gt=[np.asarray(r['boxes'],float).reshape(-1,4) for r in labels]
            for pol,sample in data(seed,sp):
                full=sample[2].numpy();keep=full[:,:,4]>=.05
                for mode,(cs,zs) in CONFIGS.items():
                    q,fb=predict(sample,seed,net,dev,cs,zs);pred,bad=scores.replace_boxes(full,keep,q,False)
                    ap=scores.score([z[z[:,4]>0] for z in pred],gt)
                    records.append(dict(seed=seed,split=sp,pol=pol,mode=mode,views=len(cs)*len(zs),invalid=bad,fallback=fb,**ap))
                    print(seed,sp,pol,mode,flush=True)
    with (OUT/'ablate.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print('records',len(records),flush=True)
if __name__=='__main__':run()
