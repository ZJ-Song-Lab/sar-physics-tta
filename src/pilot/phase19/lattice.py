"""Privileged directional Jensen contrasts from four native samples. The test-time head is unchanged."""
from sensor import *
import strictprobe
MODES=('jensen','curvature','wrongside','variance','scrambled')
def side(a,v):
    # Positive = inner strip has greater dispersion. Keep 4x16 paired samples per strip.
    x=a.mean(-1)
    def mean(z,m):
        return (z*m).sum((1,2))/m.sum((1,2)).clamp_min(1.)
    def ends(z,m):
        z=z[:,8:24];m=m[:,8:24]
        def strip(i):return mean(z[:,:,i:i+4],m[:,:,i:i+4])
        return strip(8)-strip(4),strip(20)-strip(24)
    l,r=ends(x,v)
    t,b=ends(x.transpose(1,2),v.transpose(1,2))
    return torch.stack([l,t,r,b],1)
@torch.no_grad()
def teacher(c,w,v,bg):
    w=w[...,None]
    x=c.float()/24
    mu=(x*w).sum(3)
    var=((x-mu[:,:,:,None]).square()*w).sum(3)
    gain=(np.expm1(4/24)/bg).clamp(.00001,.95)[:,None,None]
    j=((x.expm1()*gain[:,:,:,None]).log1p()*w).sum(3)-(mu.expm1()*gain).log1p()
    assert float(j.min())>=-3e-5
    s=gain*mu.exp()/(1+gain*mu.expm1())
    second=.5*s*(1-s)*var
    return torch.stack([side(z,v) for z in (j,second,var)],-1)
def targets(c,w,v,bg):
    gt=torch.cat([teacher(*batch) for batch in zip(c.split(256),w.split(256),v[...,0].split(256),bg.split(256))])
    scale=gt.std((0,1)).clamp_min(1e-7)
    values=(gt/scale).tanh()
    corr=torch.corrcoef(values.reshape(-1,3).T)
    print('target correlation',corr[0].tolist(),'sd',scale.tolist(),flush=True)
    return dict(jensen=values[...,0],curvature=values[...,1],variance=values[...,2],wrongside=values[...,0].roll(2,1),scrambled=values[...,0].roll(len(values)//2,0))
def run_arm(seed,sample,mode,dev):
    t0=time.perf_counter()
    p,d,t,corner,w=[a.to(dev) for a in sample]
    _,b,v=inputs(p,d,dev)
    bg=b.expm1().clamp_min(1/48)
    detail=targets(corner,w,v,bg)[mode]
    anc=load(BASE/'radiometry'/f'stats_{seed}.pt')[0].to(dev)
    target=to_frame(t,d).reshape(-1,2,2).transpose(1,2)
    torch.manual_seed(seed+9911)
    n=newnet(dev);opt,sch=initopt(n,dev)
    gen=torch.Generator().manual_seed(seed+2291)
    levels=2**(4*torch.rand((EPOCHS,len(d),2),generator=gen).to(dev))
    z=(torch.arange(32,device=dev)+.5)/16-1
    ring=torch.maximum(z.abs()[:,None],z.abs()[None,:])>=.6875
    hist=[]
    print('start',mode,seed,dev,flush=True)
    for ep,batches in enumerate(orders(seed,len(d),dev)):
        if ep%3==0:guard(dev)
        acc=torch.zeros(3,device=dev)
        for ix in batches:
            g=(levels[ep,ix]/24).expm1()/bg[ix]
            alt=intervene('nobin',corner[ix],w[ix],g,v[ix],anc,ring,None)
            pred,aux=n.relative(torch.cat([p[ix],alt]),d[ix].repeat(2,1))
            task=lossfn(pred,target[ix].repeat(2,1,1))
            align=F.smooth_l1_loss(*pred.chunk(2),beta=.05)
            teach=F.smooth_l1_loss(aux.tanh(),detail[ix].repeat(2,1),beta=.20)
            step(n,opt,task+.25*align+.10*teach)
            acc+=torch.stack([task.detach(),align.detach(),teach.detach()])*len(ix)
        sch.step();hist.append((acc/len(d)).tolist())
    write_net(n,mode,seed,dev,hist,time.perf_counter()-t0)
if __name__=='__main__':
    for seed in SEEDS:
        need=[m for m in MODES if not fname(m,seed).exists()]
        if not need:continue
        sample=prepare(seed)
        for k in need:
            if torch.cuda.is_initialized():torch.cuda.empty_cache()
            try:run_arm(seed,sample,k,choose_device())
            except (InterruptedError,torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
                run_arm(seed,sample,k,'cpu')
        del sample
    strictprobe.ARMS=MODES+('nobin',)
    strictprobe.main('lattice')
