"""Matched compute baselines. Paired inputs hold candidate sampling fixed."""
from shared import *
MODES=('clean','vh','shift','vh_mask','both_mask')
def view(p,mode):
    return p[..., [1,1,3,3,7,7,7,7]] if mode.startswith('vh') else p
def second(x,mode,m,edge):
    if mode in ('clean','vh'):return x
    if mode=='shift':
        # Tangential translations are restricted to the selected exterior band.
        a=x.roll(5,dims=1);b=x.roll(5,dims=2)
        a[:,8:13]=x[:,19:24];b[:,:,8:13]=x[:,:,19:24]
        shift=torch.where((edge%2==0)[:,None,None,None],a,b)
        return torch.where(m[edge].bool(),x,shift)
    if mode=='both_mask':return x*m[edge]*m[(edge+2)%4]
    return x*m[edge]
def run(data,seed,mode,dev):
    p,d,t,_=data
    torch.manual_seed(seed+9911)
    n=Head().to(dev,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(n.parameters(),lr=.002,weight_decay=.001,fused=dev=='cuda')
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,18,.00015)
    m=masks().to(dev)
    gen=torch.Generator().manual_seed(seed+177)
    p=view(p.to(dev),mode);d=d.to(dev);t=t.to(dev)
    lab=to_frame(t,d).view(-1,2,2).transpose(1,2)
    hist=[];tm=time.perf_counter()
    for ep in range(18):
        if ep%4==0:check(dev)
        n.train()
        tot=torch.zeros((),device=dev)
        for ix in torch.randperm(len(p)).to(dev).split(128):
            x=p[ix]; b=d[ix]
            edge=torch.randint(4,(len(x),),generator=gen).to(dev)
            y=n(torch.cat([x,second(x,mode,m,edge)]),b.repeat(2,1))
            loss=lossfn(y,lab[ix].repeat(2,1,1))
            opt.zero_grad(set_to_none=True)
            (64*loss).backward()
            torch._foreach_mul_([w.grad for w in n.parameters()],1/64)
            torch.nn.utils.clip_grad_norm_(n.parameters(),3.)
            opt.step()
            tot+=loss.detach()*len(ix)
        hist.append(float(tot)/len(p));sch.step()
    assert np.isfinite(hist).all()
    rec=dict(state=n.cpu().state_dict(),mode=mode,seed=seed,n=len(p),loss=hist,device=dev,seconds=time.perf_counter()-tm)
    save(rec,RUN/f'ctrl_{seed}_{mode}.pt')
    print(seed,mode,dev,len(p),round(hist[-1],4),round(rec['seconds'],1),flush=True)
if __name__=='__main__':
    print('start',choice(),torch.__version__,flush=True)
    for seed in SEEDS:
        need=[mode for mode in MODES if not (RUN/f'ctrl_{seed}_{mode}.pt').exists()]
        if not need:continue
        data=train_data(seed)
        print(seed,[hashlib.sha256(v.numpy().tobytes()).hexdigest() for v in data],flush=True)
        for mode in need:safe(lambda dev:run(data,seed,mode,dev))
        del data
