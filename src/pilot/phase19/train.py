"""Paired polarimetric reference interventions and detached edge regret."""
from reference import *
K=5
def frames(ref,d,bg):
    g,valid,fall=scene(ref,d)
    logamp=ref.clamp_min(1e-8).log()
    # Sorting by the product of co-located VV,VH amplitudes is gain invariant.
    rank=logamp.mean(-1).masked_fill(~valid,float('inf')).argsort(1)
    count=valid.sum(1)
    idx=rank.gather(1,((count[:,None]*torch.arange(1,8,2,device=d.device))//8))
    den=ref.gather(1,idx[:,:,None].expand(-1,-1,2))
    den=torch.cat([den,torch.where(bg>0,bg,g)[:,None]],1)
    f=torch.cat([(den/g[:,None]).log(),(den[:,-1:]/den).log()],-1)
    return den,f.clamp(-8,8),fall
def pack(sample,seed,dev,gain=None):
    p,d,_,ref=sample
    d=d.to(dev); ref=ref.to(dev)
    x,b,v=inputs(p,d,dev)
    amp=x.expm1();bg=b.expm1()
    if gain is not None:
        amp=amp*gain[:,None,None];bg=bg*gain;ref=ref*gain[:,None]
    den,f,fall=frames(ref,d,bg)
    a=anchor(seed,dev)
    return torch.stack([represent(amp,bg,v,s,a) for s in den.unbind(1)],1),f,fall
class EdgeRegret(nn.Module):
    def __init__(self):
        super().__init__()
        self.r=nn.Sequential(nn.Linear(15,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,4))
    def forward(self,z,d,f):
        # z is N x K x 4, relative to proposal, detached upstream
        wh=(d[:,2:4]-d[:,:2]).clamp_min(1e-6).log()
        geom=torch.cat([wh,d[:,4:]],1)[:,None].expand(-1,z.shape[1],-1)
        return self.r(torch.cat([f,geom,z,(z-z.mean(1,keepdim=True)).abs()],-1))
def fit(seed,sample,dev,mode='regret'):
    t0=time.perf_counter()
    _,d,t,_=sample
    x,f,fall=pack(sample,seed,dev)
    d=d.to(dev);t=t.to(dev)
    target=to_frame(t,d).reshape(-1,2,2).transpose(1,2)
    torch.manual_seed(seed+9911)
    n=newnet(dev);opt,sch=initopt(n,dev)
    r=EdgeRegret().to(dev);ro,rs=initopt(r,dev)
    gen=torch.Generator().manual_seed(seed+82017)
    strata=torch.rand((EPOCHS,len(d),K),generator=gen).argsort(-1)[:,:,:2].to(dev)
    hist=[]
    print('start',seed,mode,dev,len(d),int(fall.sum()),flush=True)
    for ep,batches in enumerate(orders(seed,len(d),dev)):
        if ep%4==0:check(dev)
        acc=torch.zeros(2,device=dev)
        for ix in batches:
            ids=strata[ep,ix]
            raw=x[ix[:,None],ids].flatten(0,1)
            prop=d[ix].repeat_interleave(2,0)
            pred,_=n.relative(raw,prop)
            task=lossfn(pred,target[ix].repeat_interleave(2,0))
            with torch.no_grad():
                z=pred.transpose(1,2).reshape(len(ix),2,4)
                coords=absolute(pred,prop).clamp(0,64).reshape_as(z)
                err=(coords-t[ix,None]).abs()*8
                teacher=(-err/.5).softmax(1)
            score=r(z.detach(),d[ix],f[ix[:,None],ids])
            ce=-(teacher*score.log_softmax(1)).sum(1).mean()
            step(n,opt,task)
            step(r,ro,ce)
            acc+=torch.stack([task.detach(),ce.detach()])*len(ix)
        hist.append((acc/len(d)).tolist())
        sch.step();rs.step()
        if ep%6==5:print(seed,ep+1,dev,hist[-1],round(time.perf_counter()-t0,1),flush=True)
    assert np.isfinite(hist).all()
    save(dict(state=n.cpu().state_dict(),regret=r.cpu().state_dict(),mode=mode,seed=seed,loss=hist,
              device=dev,seconds=time.perf_counter()-t0),fname(mode,seed))
def loadpair(seed,dev):
    record=load(fname('regret',seed))
    n=newnet(dev);n.load_state_dict(record['state'])
    r=EdgeRegret().to(dev);r.load_state_dict(record['regret'])
    return n.eval(),r.eval()
def infer(pair,x,d,f):
    n,r=pair
    prop=d.repeat_interleave(K,0)
    pred,_=n.relative(x.flatten(0,1),prop)
    z=pred.transpose(1,2).reshape(len(d),K,4)
    p=absolute(pred,prop).clamp(0,64).reshape_as(z)
    s=r(z,d,f)
    w=s.softmax(1)
    return p,w
def combine(p,w):
    return dict(regret=(p*w).sum(1).clamp(0,64),uniform=p.mean(1),median=p.median(1).values,
                rotated=(p*w.roll(1,1)).sum(1).clamp(0,64),single=p[:,1],ring=p[:,-1])
if __name__=='__main__':
    start()
    for seed in SEEDS:
        if fname('regret',seed).exists():continue
        _,sample=next(data(seed,'fit'))
        safe(lambda dev:fit(seed,sample,dev))
        del sample

