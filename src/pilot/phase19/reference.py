"""Disjoint, candidate-conditioned, paired reference blocks for calibrated box regression."""
from common import *
REFS=dict(np.load(HERE/'refs.npz'))
def data(seed,sp):
    items=[];ctx=[]
    for s in TRAIN if sp=='fit' else (sp,):
        if s=='rescaled':
            import prepare_inputs as prep
            with np.load(BASE/'external_cache/compact.npz') as z:
                amp=torch.from_numpy(z['img']).repeat_interleave(2,2).repeat_interleave(2,3)
            img=torch.cat([amp,torch.ones_like(amp[:,:1])],1)
            q={}
            with np.load(BASE/'external_cache/rescaled.npz') as z:
                for pol in ('vv','vh'):
                    full=z[f'{seed}_{pol}'];mask=full[:,:,4]>=.05
                    idx=torch.from_numpy(np.where(mask)[0]).long()
                    d=torch.from_numpy(full[mask])
                    p=torch.cat([prep.render(img,ix,b) for ix,b in zip(idx.split(96),d.split(96))])
                    q[pol]=dict(p=p,d=d,idx=idx,full=torch.from_numpy(full))
        else:q=read(s,seed)
        ref=torch.from_numpy(REFS['external' if s=='rescaled' else s]).view(-1,64,2)
        for pol,v in q.items():
            a=ref[v['idx']]
            if sp!='fit':yield pol,(v['p'],v['d'],v['full'],a)
            else:
                items.append([v[k] for k in ('p','d','t')]);ctx.append(a)
    if sp=='fit':yield 'fit',(*[torch.cat(z) for z in zip(*items)],torch.cat(ctx))
def scene(ref,d):
    # Detector coordinates run from 0 to 64. Exclude blocks touching the entire 2x crop.
    c=(d[:,:2]+d[:,2:4])*.5
    wh=d[:,2:4]-d[:,:2]
    q=torch.arange(4,64,8,device=d.device)
    grid=torch.cartesian_prod(q,q).flip(1)
    delta=(grid[None]-c[:,None]).abs()
    positive=(ref>0).all(2)
    ok=((delta>=wh[:,None]+4.25).any(2))&positive
    # If there are too few candidates off-window, keep all positive blocks. Log the count.
    fallback=ok.sum(1)<8
    ok=torch.where(fallback[:,None],positive,ok)
    assert (ok.sum(1)>0).all()
    g=ref.masked_fill(~ok[:,:,None],float('nan')).nanmedian(1).values
    return g,ok,fallback
def anchor(seed,dev):
    return load(BASE/'radiometry'/f'stats_{seed}.pt')[0].to(dev).expm1()
def represent(amp,bg,v,den,anc):
    gain=anc/den.clamp_min(1e-8)
    return encode((amp*gain[:,None,None]).log1p(),(bg*gain).log1p(),v)
def mapped(data,mode,seed,dev):
    p,d,_,ref=data
    d=d.to(dev);ref=ref.to(dev)
    x,b,v=inputs(p,d,dev)
    g,valid,fall=scene(ref,d)
    bg=b.expm1()
    if mode=='scene':den=g
    elif mode=='low':
        den=torch.nanquantile(ref.masked_fill(~valid[:,:,None],float('nan')),.20,dim=1)
    elif mode=='blend':den=(g*torch.where(bg>0,bg,g)).sqrt()
    elif mode=='local':den=torch.where(bg>0,bg,g)
    else:raise KeyError(mode)
    return represent(x.expm1(),bg,v,den,anchor(seed,dev))
def fit(seed,sample,mode,dev):
    p,d,t,ref=sample
    x=mapped(sample,mode,seed,dev)
    old=additional.RUN
    try:
        additional.RUN=OUT/mode
        additional.RUN.mkdir(exist_ok=True)
        path=additional.RUN/f'aux_{seed}_aux_direct.pt'
        if not path.exists():additional.train(x,d,t,seed,dev,['aux_direct'])
        path.replace(fname(mode,seed))
    finally:additional.RUN=old
if __name__=='__main__':
    start()
    for seed in SEEDS:
        modes=[k for k in (sys.argv[1:] or ['scene','low','blend']) if not fname(k,seed).exists()]
        if not modes:continue
        _,sample=next(data(seed,'fit'))
        for k in modes:
            print('reference',k,seed,flush=True)
            safe(lambda dev:fit(seed,sample,k,dev))
        del sample

