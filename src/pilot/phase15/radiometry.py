"""Exploratory train-only calibration, after observing the transfer failure."""
from shared import *
import additional,transfer
ROOT17=BASE/'radiometry'
ROOT17.mkdir(exist_ok=True)
NEW=('offset','ratio','mix')
def path(seed,key):return ROOT17/key/f'aux_{seed}_aux_direct.pt'
def inputs(p,d,dev):
    z=(torch.arange(32,device=dev)+.5)/16-1
    ring=torch.maximum(z.abs()[:,None],z.abs()[None,:])>=.6875
    b=d.to(dev)
    loc=4*(b[:,:2]+b[:,2:4])[:,:,None]+8*(b[:,2:4]-b[:,:2])[:,:,None]*z
    valid=(loc>=.5)&(loc<=511.5)
    v=(valid[:,0,None,:]&valid[:,1,:,None])
    ref=v&ring
    ref=torch.where((ref.sum((1,2))>=16)[:,None,None],ref,v)
    x=(p[...,:2].to(dev).float()+4.5).clamp_min(0)
    bg=x.masked_fill(~ref[...,None],float('nan')).flatten(1,2).nanmedian(1).values
    assert bg.isfinite().all()
    return x,bg,v[...,None]
def encode(p,d,stats,seed,dev):
    x,bg,v=inputs(p,d,dev)
    anchor,lo,hi=stats.to(dev).unbind()
    use=((bg<lo)|(bg>hi)).any(1)
    center=anchor[None,None,None]
    scale=anchor.expm1()/bg.expm1().clamp_min(1/48)
    corrected=(x.expm1()*scale[:,None,None,:]).log1p()
    shifted=x-bg[:,None,None,:]+center
    def represent(a):
        delta=(a-center).clamp(-3,5)
        u=((delta-.12)/2).clamp(0,1)
        return (torch.cat([a-4.5,delta,u.amin(3,keepdim=True),u.amax(3,keepdim=True),u],3)*v).half()
    # Keep the exact phase 16 representation in the frozen rank expert.
    rank=transfer.encode(p,d,seed,dev)['rank_all']
    ratio=represent(corrected)
    return dict(offset=represent(shifted),ratio=ratio,mix=torch.cat([ratio[...,:4],rank[...,:4]],3),
                rank=rank,source=p.to(dev)),use
def train(seed,dev):
    p,d,t,_=train_data(seed)
    _,bg,_=inputs(p,d,dev)
    stats=torch.quantile(bg,torch.tensor([.5,.005,.995],device=dev),dim=0)
    save(stats.cpu(),ROOT17/f'stats_{seed}.pt')
    enc,flag=encode(p,d,stats,seed,dev)
    print('source training',seed,stats.tolist(),float(flag.float().mean()),flush=True)
    old=additional.RUN
    try:
        for k in NEW:
            if path(seed,k).exists():continue
            print('arm',seed,k,dev,flush=True)
            additional.RUN=ROOT17/k
            additional.RUN.mkdir(exist_ok=True)
            additional.train(enc[k],d,t,seed,dev,['aux_direct'])
    finally:additional.RUN=old
@torch.inference_mode()
def infer(seed,dev):
    stats=load(ROOT17/f'stats_{seed}.pt')
    paths={k:path(seed,k) for k in NEW}
    paths.update(rank=transfer.path(seed,'rank_all'),source=RUN/f'aux_{seed}_aux_direct.pt')
    nets={}
    for k,p in paths.items():
        n=additional.AxialCNN()
        n.load_state_dict(load(p)['state'])
        nets[k]=n.eval().to(dev,memory_format=torch.channels_last)
    for sp in ('new','blind','external'):
        check(dev)
        for pol,v in read(sp,seed).items():
            dest=ROOT17/f'pred_{seed}_{sp}_{pol}.npz'
            if dest.is_file():continue
            d=v['d'].to(dev)
            enc,flag=encode(v['p'],d,stats,seed,dev)
            out={}
            for k,n in nets.items():
                out[k]=torch.cat([n(x,b) for x,b in zip(enc[k].split(256),d.split(256))])
            for k,y in [('rank',out['rank']),('ratio',out['ratio']),('raw',d[:,:4])]:
                out['switch_'+k]=torch.where(flag[:,None],y,out['source'])
            out['mean_rank']=(out['source']+out['rank'])/2
            assert all(y.isfinite().all() for y in out.values())
            tmp=dest.with_suffix('.part')
            with tmp.open('wb') as file:np.savez_compressed(file,**{k:a.cpu().numpy() for k,a in out.items()})
            tmp.replace(dest)
            print('switch',seed,sp,pol,len(d),int(flag.sum()),dev,flush=True)
            del enc
if __name__=='__main__':
    for seed in SEEDS:
        safe(lambda dev:train(seed,dev))
        safe(lambda dev:infer(seed,dev))

