"""Calibrate the order of sampling, sensor gain and digital rounding on the sparse native grid."""
from extract import *
from reference import TRAIN
import prepare_inputs as prep
import strictprobe as probe
ARMS=('postfloat','postbalanced','prejitter','postjitter')
def collect(im,idx,box):
    h=(box[:,2:4]-box[:,:2])*8
    c=(box[:,:2]+box[:,2:4])*4
    z=(torch.arange(32)+.5)/16-1
    loc=c[:,:,None]+h[:,:,None]*z-.5
    m=loc.clamp(0,511)
    x=m[:,0,None,:].expand(-1,32,-1)
    y=m[:,1,:,None].expand(-1,-1,32)
    ix=x.long();iy=y.long()
    ox=(ix+1).clamp_max(511);oy=(iy+1).clamp_max(511)
    a=x-ix;b=y-iy
    cx=torch.stack((ix,ox,ix,ox),-1);cy=torch.stack((iy,iy,oy,oy),-1)
    w=torch.stack(((1-a)*(1-b),a*(1-b),(1-a)*b,a*b),-1)
    q=im.permute(0,2,3,1)[idx[:,None,None,None],cy,cx]
    v=((loc[:,0,None,:]>=0)&(loc[:,0,None,:]<=511)&(loc[:,1,:,None]>=0)&(loc[:,1,:,None]<=511))
    assert ((q[...,2].float()*w).sum(-1)[v]>.99).all()
    return q[...,:2].contiguous(),w,v
def prepare(seed):
    prep.ROOT=ROOT
    arr=[]
    for sp in TRAIN:
        im,ids=prep.load_im(sp)
        for pol,g in read(sp,seed).items():
            idx=torch.from_numpy(ids[f'i{seed}_{pol}']).long()
            assert torch.equal(idx,g['idx'])
            corners,weights,mask=collect(im,idx,g['d'])
            x=(weights[...,None]*corners).sum(3)/24-4.5
            diff=(x-g['p'][...,:2]).abs()[mask]
            assert diff.max()<.006,(sp,pol,diff.max())
            arr.append((g['p'],g['d'],g['t'],corners,weights))
        del im
    return [torch.cat(t) for t in zip(*arr)]
def intervene(mode,corner,w,gain,v,anc,ring,eps):
    def expose(a,g):
        return 24*((a.float()/24).expm1()*g).log1p()
    if mode.startswith('post'):
        z=expose((corner*w[...,None]).sum(3),gain[:,None,None])
        e=eps[:,None,None]
        if mode=='postbalanced':
            z=.5*((z+e).round()+(z-e).round())
        if mode=='postjitter':z=(z+e).round()
        z=z.clamp(0,255)
    else:
        z=expose(corner,gain[:,None,None,None])
        if mode=='balanced':
            e=eps[:,None,None,None]
            z=.5*((z+e).round()+(z-e).round())
        elif mode=='prejitter':z=(z+eps[:,None,None,None]).round()
        z=(z.clamp(0,255)*w[...,None]).sum(3)
    x=z/24
    m=ring&v[...,0]
    m=torch.where((m.sum((1,2))>=16)[:,None,None],m,v[...,0])
    bg=x.masked_fill(~m[...,None],float('nan')).flatten(1,2).nanmedian(1).values
    a=(x.expm1()*(anc.expm1()/bg.expm1().clamp_min(1/48))[:,None,None]).log1p()
    return encode(a,anc.expand(len(x),-1),v)
def fit(seed,sample,mode,dev):
    t0=time.perf_counter()
    p,d,t,corner,w=[a.to(dev) for a in sample]
    _,b,v=inputs(p,d,dev)
    bg=b.expm1().clamp_min(1/48)
    anc=load(BASE/'radiometry'/f'stats_{seed}.pt')[0].to(dev)
    target=to_frame(t,d).reshape(-1,2,2).transpose(1,2)
    torch.manual_seed(seed+9911)
    n=newnet(dev);opt,sch=initopt(n,dev)
    gen=torch.Generator().manual_seed(seed+2291)
    levels=2**(4*torch.rand((EPOCHS,len(d),2),generator=gen).to(dev))
    eps=torch.rand((EPOCHS,len(d),2),generator=gen).to(dev)-.5
    z=(torch.arange(32,device=dev)+.5)/16-1
    ring=torch.maximum(z.abs()[:,None],z.abs()[None,:])>=.6875
    hist=[]
    print('start',mode,seed,dev,flush=True)
    for ep,batches in enumerate(orders(seed,len(d),dev)):
        if ep%3==0:guard(dev)
        acc=torch.zeros(2,device=dev)
        for ix in batches:
            g=(levels[ep,ix]/24).expm1()/bg[ix]
            alt=intervene(mode,corner[ix],w[ix],g,v[ix],anc,ring,eps[ep,ix])
            pred,_=n.relative(torch.cat([p[ix],alt]),d[ix].repeat(2,1))
            task=lossfn(pred,target[ix].repeat(2,1,1))
            align=F.smooth_l1_loss(*pred.chunk(2),beta=.05)
            step(n,opt,task+.25*align)
            acc+=torch.stack([task.detach(),align.detach()])*len(ix)
        sch.step();hist.append((acc/len(d)).tolist())
    write_net(n,mode,seed,dev,hist,time.perf_counter()-t0)
if __name__=='__main__':
    for _ in range(600):
        if (HERE/'sensor'/'averages.csv').exists():break
        time.sleep(4)
    else:raise RuntimeError('check sensor training')
    for seed in SEEDS:
        need=[m for m in ARMS if not fname(m,seed).exists()]
        if not need:continue
        sample=prepare(seed)
        print('native interpolation checked',seed,len(sample[0]),flush=True)
        for k in need:
            if torch.cuda.is_initialized():torch.cuda.empty_cache()
            try:fit(seed,sample,k,choose_device())
            except (InterruptedError,torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
                fit(seed,sample,k,'cpu')
        del sample
    from sensor import ARMS as initial
    from counterfactual import ARMS as spatial
    probe.ARMS=ARMS+initial+spatial+SCHEMES
    probe.main('strict')
