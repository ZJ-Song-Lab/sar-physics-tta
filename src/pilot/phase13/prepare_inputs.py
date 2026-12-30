"""Training/eval tensors from the frozen experiment export. CPU-only preparation."""
from pathlib import Path
import json,hashlib,sys,os
import numpy as np
import torch
from torchvision.ops import roi_align
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('SAR_PROJECT_ROOT', str(HERE.parents[2])))
CACHE=HERE/'cache'
CACHE.mkdir(exist_ok=True)
SEEDS=(3407,42,123,2026,827)
def load_im(sp):
    source=ROOT/'native9'/f'{sp}.npz'
    with np.load(source) as a:
        valid=np.unpackbits(a['mask'],axis=2).astype(bool)
        pix=np.zeros((*valid.shape,3),np.uint8)
        pix[valid,:2]=a['amp']
        pix[valid,2]=1
        ids={k:a[k] for k in a.files if k.startswith('i')}
    return torch.from_numpy(pix).permute(0,3,1,2),ids

@torch.no_grad()
def render(img,ids,d):
    # For the one-sided inward jitter, every shifted 2x window is nested in its original one.
    c=(d[:,:2]+d[:,2:4])*4
    w=(d[:,2:4]-d[:,:2])*8
    u,i=ids.unique(return_inverse=True)
    v=roi_align(img[u].contiguous().float(),torch.cat([i[:,None].float(),c-w,c+w],1),32,aligned=True,sampling_ratio=1)
    q=(torch.arange(32)+.5)/16-1
    loc=c[:,:,None]+w[:,:,None]*q
    ins=(loc>=.5)&(loc<=511.5)
    m=v[:,2:3]>.99
    assert not ((~m[:,0])&ins[:,0,None,:]&ins[:,1,:,None]).any()
    ring=torch.maximum(q.abs()[:,None],q.abs()[None,:])>=.6875
    x=v[:,:2]/24
    bg=x.masked_fill(~(m&ring),float('nan')).flatten(2).nanmedian(2).values[:,:,None,None].nan_to_num(4.)
    delta=(x-bg).clamp(-3,5)*m
    a=((delta-.12)/2).clamp(0,1)
    return torch.cat([(x-4.5)*m,delta,a.amin(1,keepdim=True),a.amax(1,keepdim=True),a],1).permute(0,2,3,1).contiguous().half()
def build():
    torch.set_num_threads(3)
    for folder in ('native9','profiles8'):
        for name,h in json.loads((ROOT/folder/'manifest.json').read_text()).items():
            assert hashlib.sha256((ROOT/folder/name).read_bytes()).hexdigest()==h
    for sp in ('cal','holdout','fresh','new','blind'):
        img,ids=load_im(sp)
        fit=sp not in ('new','blind')
        for seed in SEEDS:
            dest=CACHE/f'{sp}_{seed}.pt'
            if dest.exists(): continue
            data={}
            with np.load(ROOT/'profiles8'/f's{seed}.npz') as z:
                for pol in ['vv','vh']:
                    key=f'{sp}_{pol}'
                    full=z[key+'_d']
                    idx=torch.from_numpy(ids[f'i{seed}_{pol}']).long()
                    if not fit:
                        assert np.array_equal(idx.numpy(),np.where(full[:,:,4]>=.05)[0])
                    d=torch.from_numpy(full if fit else full[full[:,:,4]>=.05])
                    assert len(d)==len(idx)
                    features=[]
                    for ix,b in zip(idx.split(96),d.split(96)):
                        features.append(render(img,ix,b))
                    item=dict(p=torch.cat(features),d=d,full=torch.from_numpy(full),idx=idx)
                    if fit:
                        item['t']=torch.from_numpy(z[key+'_t'])
                        rng=torch.Generator().manual_seed(seed+len(idx))
                        axis=torch.randint(4,(len(d),),generator=rng)
                        frac=(1+torch.randint(2,(len(d),),generator=rng))/8
                        sel=torch.nn.functional.one_hot(axis,4).float()
                        wh=d[:,2:4]-d[:,:2]
                        j=d.clone()
                        j[:,:4]+=sel*frac[:,None]*torch.cat([wh,-wh],1)
                        item.update(j=j,side=axis,jp=torch.cat([render(img,ix,b) for ix,b in zip(idx.split(96),j.split(96))]))
                    data[pol]=item
            tmp=dest.with_suffix('.part')
            torch.save(data,tmp)
            tmp.replace(dest)
            print(sp,seed,dest.stat().st_size,flush=True)
        del img
if __name__=='__main__': build()

