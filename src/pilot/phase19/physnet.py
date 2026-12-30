"""Physics-conditioned polarimetric refinement pilot.

The frozen proposal detector is unchanged.  The refinement head receives the
existing radiometric representation plus four explicit VV/VH invariants: total
backscatter relative to the local reference, co-polar contrast relative to the
reference, its magnitude, and a bounded two-channel balance.  The experiment
is deliberately trained with the same source candidates, order, seeds and loss
as ``nobin`` so that any change is attributable to the representation.
"""
import os, time, csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from common import *
from radiometry import inputs
from additional import _block, Residual
from reference import data

OUT = HERE / 'phys'
OUT.mkdir(exist_ok=True)

class PhysAxialCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(_block(12, 24), _block(24, 64, stride=2),
                                   Residual(), Residual(), _block(64, 16, 1))
        self.readout = nn.Sequential(nn.Linear(2*2*16*16 + 3, 192), nn.SiLU(),
                                     nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 4))
    def relative(self, p, d):
        with torch.autocast('cuda', dtype=torch.float16, enabled=p.is_cuda):
            h = self.trunk((p if p.is_cuda else p.float()).permute(0, 3, 1, 2))
        h = h.float()
        z = torch.stack([torch.cat((h.mean(k), h.amax(k)), 1).flatten(1)
                         for k in (2, 3)], 1)
        wh = (d[:, 2:4]-d[:, :2]).clamp_min(1e-5).log()
        geom = torch.stack((wh, wh.flip(1), 2*d[:, 4:5].expand_as(wh)-1), 2)
        out = self.readout(torch.cat((z, z.flip(1), geom), -1))
        center = .5 + .45*out[..., 0].tanh()
        radius = .5*(.4*out[..., 1]).clamp(-1.75, 1.5).exp()
        aux = out[..., 2:].transpose(1, 2).flatten(1)
        return torch.stack((center-radius, center+radius), 2), aux
    def forward(self, p, d):
        coords, _ = self.relative(p, d)
        return absolute(coords, d).clamp(0, 64)

def phys_encode_values(x, bg, v, base=None):
    # ``base`` preserves the exact renderer representation when the raw
    # proposal already contains it.  Re-rendering the base channels changes
    # border/background handling on the external sensor and is disallowed.
    if base is None:
        base = encode(x, bg, v)
    base = base.float()
    amp = x.expm1().clamp_min(0)
    bamp = bg.expm1().clamp_min(1/48)
    eps = 1/48
    # Log total power is a stable proxy for sigma0 under the available
    # amplitude-only data.  Both terms are relative to the local background.
    total = torch.log(amp.square().mean(-1).clamp_min(eps))
    btotal = torch.log(bamp.square().mean(-1).clamp_min(eps))
    energy = (total-btotal[:, None, None]).clamp(-6, 6)
    # Relative co-polar contrast suppresses common gain and keeps the feature
    # meaningful when the two channels have different background levels.
    ratio = ((amp[..., 0]+eps).log()-(amp[..., 1]+eps).log())
    bratio = (bamp[:, 0]+eps).log()-(bamp[:, 1]+eps).log()
    contrast = (ratio-bratio[:, None, None]).clamp(-6, 6)
    magnitude = contrast.abs().clamp(0, 6)
    balance = ((amp[..., 0]-amp[..., 1])/(amp[..., 0]+amp[..., 1]+eps)).clamp(-1, 1)
    extra = torch.stack((energy, contrast, magnitude, balance), -1)
    return torch.cat((base, extra*v), -1).half()

def phys_encode(p, d, dev):
    x, bg, v = inputs(p, d, dev)
    return phys_encode_values(x, bg, v, p.to(dev)[..., :8])

def train_one(seed, dev):
    out = OUT/f'phys_{seed}.pt'
    if out.exists():
        return
    p,d,t,_ = train_data(seed)
    p,d,t = p.to(dev), d.float().to(dev), t.float().to(dev)
    x = phys_encode(p,d,dev)
    target = to_frame(t,d).reshape(-1,2,2).transpose(1,2)
    torch.manual_seed(seed+9911)
    net = PhysAxialCNN().to(dev, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001, fused=dev=='cuda')
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, .00015)
    hist=[]; t0=time.perf_counter()
    for ep,batches in enumerate(orders(seed,len(d),dev)):
        acc=torch.zeros((),device=dev)
        for ix in batches:
            pred,_=net.relative(x[ix],d[ix])
            loss=lossfn(pred,target[ix])
            opt.zero_grad(set_to_none=True); (64*loss).backward()
            torch._foreach_mul_([w.grad for w in net.parameters() if w.grad is not None],1/64)
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.); opt.step()
            acc += loss.detach()*len(ix)
        sch.step(); hist.append(float(acc/len(d)))
        if ep%6==5: print('seed',seed,'epoch',ep+1,'loss',hist[-1],flush=True)
    save(dict(state=net.cpu().state_dict(),mode='phys',seed=seed,loss=hist,
              device=str(dev),seconds=time.perf_counter()-t0),out)
    print('saved',out,flush=True)

@torch.inference_mode()
def evaluate_one(seed, dev):
    path=OUT/f'phys_{seed}.pt'; record=load(path)
    net=PhysAxialCNN().to(dev,memory_format=torch.channels_last); net.load_state_dict(record['state']); net.eval()
    records=[]
    for sp in ('new','blind','external','rescaled'):
        labels=rows('external' if sp=='rescaled' else sp)
        gt=[np.asarray(r['boxes'],float).reshape(-1,4) for r in labels]
        for pol,sample in data(seed,sp):
            p,d,full,_=sample; d=d.to(dev); full=full.numpy()
            keep=full[:,:,4]>=.05; assert np.array_equal(full[keep],sample[1].numpy())
            vals=[]
            for i in range(0,len(d),256):
                q=phys_encode(p[i:i+256],d[i:i+256],dev)
                vals.append(net(q,d[i:i+256]).cpu())
            q=torch.cat(vals).numpy(); pred,bad=scores.replace_boxes(full,keep,q,False)
            ap=scores.score([z[z[:,4]>0] for z in pred],gt)
            records.append(dict(seed=seed,split=sp,pol=pol,mode='phys',invalid=bad,**ap))
            print(seed,sp,pol,flush=True)
    dest=OUT/'scores.csv'; exists=dest.exists()
    with dest.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));
        if not exists:w.writeheader()
        w.writerows(records)

if __name__=='__main__':
    dev=os.environ.get('PHYS_DEVICE','cpu')
    seed=int(os.environ.get('PHYS_SEED','3407'))
    train_one(seed,dev); evaluate_one(seed,dev)
