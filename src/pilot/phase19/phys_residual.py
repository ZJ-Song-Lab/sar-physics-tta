"""Zero-initialized physical residual on top of the validated scene baseline.

The base refiner is frozen.  A small head sees only gain-invariant VV/VH
statistics from the scene-normalized patch and predicts a bounded relative-box
correction.  At initialization the correction is exactly zero, which gives a
paired safety check against the existing ``nobin`` predictions.
"""
import os, time, csv
import numpy as np
import torch
from torch import nn
from common import *
from reference import data, scene, represent, anchor
from radiometry import inputs
import scores

OUT=HERE/'phys'; OUT.mkdir(exist_ok=True)

def physical_stats(x, bg):
    amp=x.expm1().clamp_min(0); bamp=bg.expm1().clamp_min(1/48); eps=1/48
    energy=(torch.log(amp.square().mean(-1).clamp_min(eps))-
            torch.log(bamp.square().mean(-1).clamp_min(eps))[:,None,None]).clamp(-6,6)
    ratio=(amp[...,0]+eps).log()-(amp[...,1]+eps).log()
    bratio=(bamp[:,0]+eps).log()-(bamp[:,1]+eps).log()
    contrast=(ratio-bratio[:,None,None]).clamp(-6,6)
    magnitude=contrast.abs().clamp(0,6)
    balance=((amp[...,0]-amp[...,1])/(amp[...,0]+amp[...,1]+eps)).clamp(-1,1)
    maps=torch.stack((energy,contrast,magnitude,balance),-1)
    return torch.cat((maps.mean((1,2)),maps.amax((1,2))),-1)

def scene_inputs(sample, seed, dev):
    p,d,full,ref=sample
    d=d.to(dev); ref=ref.to(dev); x,b,v=inputs(p,d,dev)
    amp=x.expm1(); bg=b.expm1(); g,valid,fall=scene(ref,d)
    anc=anchor(seed,dev); gain=anc/g.clamp_min(1e-8)
    xx=(amp*gain[:,None,None]).log1p(); bb=(bg*gain).log1p()
    base=represent(amp,bg,v,g,anc)
    stat=physical_stats(xx,bb)
    return base,stat,d,fall

class PhysResidual(nn.Module):
    def __init__(self, seed, dev):
        super().__init__()
        self.base=additional.AxialCNN()
        self.base.load_state_dict(load(fname('nobin',seed))['state'])
        self.base.to(dev).eval()
        for p in self.base.parameters(): p.requires_grad_(False)
        self.delta=nn.Sequential(nn.Linear(14,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,4)).to(dev)
        nn.init.zeros_(self.delta[-1].weight); nn.init.zeros_(self.delta[-1].bias)
    def forward(self, x, stat, d):
        with torch.no_grad(): pred,_=self.base.relative(x,d)
        wh=(d[:,2:4]-d[:,:2]).clamp_min(1e-5).log()
        geom=torch.stack((wh,wh.flip(1),2*d[:,4:5].expand_as(wh)-1),2).flatten(1)
        delta=.08*self.delta(torch.cat((stat,geom),1)).tanh().view(-1,2,2)
        return pred+delta

def train_one(seed,dev):
    path=OUT/f'phys_residual_{seed}.pt'
    if path.exists(): return
    _,sample=next(data(seed,'fit'))
    p,d,t,ref=sample
    base,stat,d,fall=scene_inputs((p,d,None,ref),seed,dev)
    t=t.to(dev); target=to_frame(t,d).reshape(-1,2,2).transpose(1,2)
    net=PhysResidual(seed,dev)
    opt=torch.optim.AdamW(net.delta.parameters(),lr=.003,weight_decay=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,.0003)
    hist=[];t0=time.perf_counter()
    for ep,batches in enumerate(orders(seed,len(d),dev)):
        acc=0.
        for ix in batches:
            pred=net(base[ix],stat[ix],d[ix]); loss=lossfn(pred,target[ix])
            opt.zero_grad(set_to_none=True); (64*loss).backward()
            torch._foreach_mul_([w.grad for w in net.delta.parameters() if w.grad is not None],1/64)
            nn.utils.clip_grad_norm_(net.delta.parameters(),3.);opt.step();acc+=float(loss.detach())*len(ix)
        sch.step();hist.append(acc/len(d))
        if ep%6==5:print('seed',seed,'epoch',ep+1,'loss',hist[-1],flush=True)
    save(dict(state=net.delta.cpu().state_dict(),mode='phys_residual',seed=seed,loss=hist,
              seconds=time.perf_counter()-t0),path)
    print('saved',path,flush=True)

@torch.inference_mode()
def evaluate_one(seed,dev):
    net=PhysResidual(seed,dev); net.delta.load_state_dict(load(OUT/f'phys_residual_{seed}.pt')['state']);net.eval(); records=[]
    for sp in ('new','blind','external','rescaled'):
        labels=rows('external' if sp=='rescaled' else sp);gt=[np.asarray(r['boxes'],float).reshape(-1,4) for r in labels]
        for pol,sample in data(seed,sp):
            full=sample[2].numpy();keep=full[:,:,4]>=.05
            base,stat,d,fall=scene_inputs(sample,seed,dev); vals=[]
            for i in range(0,len(d),256): vals.append(net(base[i:i+256],stat[i:i+256],d[i:i+256]))
            q=torch.cat(vals); pred,bad=scores.replace_boxes(full,keep,absolute(q,d).clamp(0,64).cpu().numpy(),False)
            ap=scores.score([z[z[:,4]>0] for z in pred],gt)
            records.append(dict(seed=seed,split=sp,pol=pol,mode='phys_residual',invalid=bad,**ap));print(seed,sp,pol,flush=True)
    path=OUT/'residual_scores.csv';
    exists=path.exists()
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        if not exists:w.writeheader()
        w.writerows(records)

if __name__=='__main__':
    seed=int(os.environ.get('PHYS_SEED','3407'));dev=os.environ.get('PHYS_DEVICE','cpu')
    train_one(seed,dev);evaluate_one(seed,dev)
