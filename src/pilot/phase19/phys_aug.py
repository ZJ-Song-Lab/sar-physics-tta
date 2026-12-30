"""Paired radiometric augmentation for the physics-conditioned head."""
import os, time
import numpy as np
import torch
import torch.nn.functional as F
from common import *
from radiometry import inputs
from reference import data
from repeat import prepare
from physnet import PhysAxialCNN, phys_encode_values, evaluate_one

OUT=HERE/'phys'

def alt_values(corner,w,gain,v,anc,ring):
    # Same continuous exposure intervention used by the validated ``nobin``
    # control, while retaining raw values for the added physical channels.
    z=24*((corner.float()/24).expm1()*gain[:,None,None,None]).log1p()
    z=(z.clamp(0,255)*w[...,None]).sum(3)
    x=z/24
    m=ring&v[...,0]
    m=torch.where((m.sum((1,2))>=16)[:,None,None],m,v[...,0])
    bg=x.masked_fill(~m[...,None],float('nan')).flatten(1,2).nanmedian(1).values
    corrected=((x.expm1()*(anc.expm1()/bg.expm1().clamp_min(1/48))[:,None,None]).clamp_min(0)).log1p()
    return corrected,anc.expand(len(x),-1),v

def train_one(seed,dev):
    out=OUT/f'phys_aug_{seed}.pt'
    if out.exists(): return
    p,d,t,corner,w=prepare(seed)
    p,d,t,corner,w=[a.to(dev) for a in (p,d,t,corner,w)]
    _,bg,v=inputs(p,d,dev)
    clean=phys_encode_values(p[...,:2]+4.5,bg,v,p[...,:8])
    anc=load(BASE/'radiometry'/f'stats_{seed}.pt')[0].to(dev)
    z=(torch.arange(32,device=dev)+.5)/16-1
    ring=torch.maximum(z.abs()[:,None],z.abs()[None,:])>=.6875
    target=to_frame(t,d).reshape(-1,2,2).transpose(1,2)
    torch.manual_seed(seed+9911)
    net=PhysAxialCNN().to(dev,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=dev=='cuda')
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,.00015)
    gen=torch.Generator().manual_seed(seed+2291)
    levels=2**(4*torch.rand((EPOCHS,len(d),2),generator=gen).to(dev))
    hist=[]; t0=time.perf_counter()
    for ep,batches in enumerate(orders(seed,len(d),dev)):
        acc=torch.zeros(2,device=dev)
        for ix in batches:
            gain=(levels[ep,ix]/24).expm1()/bg[ix].clamp_min(1/48)
            xa,ba,va=alt_values(corner[ix],w[ix],gain,v[ix],anc,ring)
            alt=phys_encode_values(xa,ba,va,encode(xa,ba,va))
            pred,_=net.relative(torch.cat((clean[ix],alt)),d[ix].repeat(2,1))
            task=lossfn(pred,target[ix].repeat(2,1,1))
            align=F.smooth_l1_loss(*pred.chunk(2),beta=.05)
            step(net,opt,task+.25*align)
            acc += torch.stack((task.detach(),align.detach()))*len(ix)
        sch.step();hist.append((acc/len(d)).tolist())
        if ep%6==5:print('seed',seed,'epoch',ep+1,'task',hist[-1][0],'align',hist[-1][1],flush=True)
    save(dict(state=net.cpu().state_dict(),mode='phys_aug',seed=seed,loss=hist,
              device=str(dev),seconds=time.perf_counter()-t0),out)
    print('saved',out,flush=True)

if __name__=='__main__':
    seed=int(os.environ.get('PHYS_SEED','3407'));dev=os.environ.get('PHYS_DEVICE','cpu')
    train_one(seed,dev)
    # Reuse the deterministic evaluator after temporarily exposing this model.
    old=OUT/f'phys_{seed}.pt'; new=OUT/f'phys_aug_{seed}.pt'
    if old.exists(): old.unlink()
    import shutil; shutil.copy2(new,old)
    evaluate_one(seed,dev)
