"""Four-cell factorial training: change proposal coordinates, change background calibration, or both."""
from common import *
from exposure import views
ARMS=('factor','align','mixed','permuted')
def jitter(p,d,u):
    # Same spatial resampling operator for both radiometric views.
    # The shifted, smaller crop remains inside the 2x original crop.
    n=len(d)
    wh=d[:,2:4]-d[:,:2]
    ctr=.5*(d[:,:2]+d[:,2:4])
    scale=.74+.20*u[:,:2]
    shift=(2*u[:,2:]-1)*(1-scale)*.85
    cf=ctr+wh*shift
    half=wh*scale*.5
    dd=torch.cat([cf-half,cf+half,d[:,4:]],1)
    a=(torch.arange(32,device=d.device)+.5)/16-1
    grid=torch.stack(torch.meshgrid(a,a,indexing='xy'),-1)[None]
    grid=grid*scale[:,None,None]+shift[:,None,None]
    moved=F.grid_sample(p.permute(0,3,1,2).float(),grid.repeat(2,1,1,1),mode='bilinear',align_corners=False)
    return moved.permute(0,2,3,1).half(),dd
def factorial(seed,sample,arm,dev):
    t0=time.perf_counter()
    p,d,t,_=sample
    d=d.to(dev);t=t.to(dev)
    a,b,_=views(p,d,seed,dev)
    torch.manual_seed(seed+9911)
    n=newnet(dev);opt,sch=initopt(n,dev)
    hist=[]
    rng=torch.Generator().manual_seed(8729+seed)
    draw=torch.rand((EPOCHS,len(d),4),generator=rng).to(dev)
    print('start',arm,seed,dev,flush=True)
    for ep,batches in enumerate(orders(seed,len(d),dev)):
        if ep%2==0:check(dev)
        acc=torch.zeros(4,device=dev)
        for ix in batches:
            q=d[ix]
            x=torch.cat([a[ix],b[ix]],0)
            y,r=jitter(x,q,draw[ep,ix])
            prop=torch.cat([q,q,r,r])
            target=to_frame(t[ix].repeat(4,1),prop).reshape(-1,2,2).transpose(1,2)
            pred,_=n.relative(torch.cat([x,y]),prop)
            task=lossfn(pred,target)
            # Pull all four predictions into the unperturbed proposal chart.
            z=to_frame(absolute(pred,prop),q.repeat(4,1)).reshape(4,-1,4)
            u,v,w,h=z.unbind()
            def dist(l,r):return F.smooth_l1_loss(l,r,beta=.05)
            first=.25*(dist(u,v)+dist(w,h)+dist(u,w)+dist(v,h))
            mixed=dist(v-u,h-w)
            placebo=dist(v-u,(h-w).roll(1,0))
            vec=torch.stack([task,first,mixed,placebo])
            penalty={'factor':0.,'align':first,'mixed':mixed,'permuted':placebo}[arm]
            step(n,opt,task+.5*penalty)
            acc+=vec.detach()*len(ix)
        hist.append((acc/len(d)).tolist());sch.step()
        if ep%6==5:print(seed,arm,ep+1,dev,hist[-1],round(time.perf_counter()-t0,1),flush=True)
    write_net(n,arm,seed,dev,hist,time.perf_counter()-t0)
if __name__=='__main__':
    start()
    for seed in SEEDS:
        need=[m for m in ARMS if not fname(m,seed).exists()]
        if not need:continue
        sample=train_data(seed)
        for m in need:safe(lambda dev:factorial(seed,sample,m,dev))
        del sample

