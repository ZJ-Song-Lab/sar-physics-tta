"""Supervise clean and attenuated views, including the same scale range as the prior stress test."""
from common import *
MODES=('common','independent')
def fit(seed,data,mode,dev):
    t0=time.perf_counter()
    p,d,t,_=data
    x,b,v=inputs(p,d,dev)
    amp=x.expm1();bg=b.expm1()
    d,t=d.to(dev),t.to(dev)
    clean=encode(x,b,v)
    target=to_frame(t,d).reshape(-1,2,2).transpose(1,2)
    torch.manual_seed(seed+9911)
    n=newnet(dev);opt,sch=initopt(n,dev)
    hist=[]
    rng=torch.Generator().manual_seed(2407+seed)
    u=torch.rand((EPOCHS,len(d),2),generator=rng).to(dev)
    factors=torch.exp2(-10*(u if mode=='independent' else u[:,:,:1]))
    for ep,batches in enumerate(orders(seed,len(d),dev)):
        if ep%4==0:check(dev)
        acc=torch.zeros((),device=dev)
        for ix in batches:
            g=factors[ep,ix]
            alt=encode((amp[ix]*g[:,None,None]).log1p(),(bg[ix]*g).log1p(),v[ix])
            pred,_=n.relative(torch.cat([clean[ix],alt]),d[ix].repeat(2,1))
            loss=lossfn(pred,target[ix].repeat(2,1,1))
            step(n,opt,loss)
            acc+=loss.detach()*len(ix)
        hist.append(float(acc)/len(d));sch.step()
    write_net(n,mode,seed,dev,hist,time.perf_counter()-t0)
if __name__=='__main__':
    start()
    for seed in SEEDS:
        need=[m for m in MODES if not fname(m,seed).exists()]
        if not need:continue
        data=train_data(seed)
        for m in need:safe(lambda dev:fit(seed,data,m,dev))
        del data

