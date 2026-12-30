"""Coupled sampling of quantized amplitudes and background estimates for localization.
Same 5 forwards per example and the same detector throughout. See coupling.md.
"""
from sensor import *
import strictprobe
ARMS20=('joint','interaction','main_effects','unpaired','clean5')
def five(p,cnr,w,bg,valid,anc,ring,level,control):
    gain=(level/24).expm1()/bg
    exposed=24*((cnr.float()/24).expm1()*gain[:,None,None,None]).log1p()
    # Importantly, the two quantities use the same original scene and the same intervention.
    smooth=(exposed.clamp(0,255)*w[...,None]).sum(3)/24
    coded=(exposed.round().clamp(0,255)*w[...,None]).sum(3)/24
    m=ring&valid[...,0]
    m=torch.where((m.sum((1,2))>=16)[:,None,None],m,valid[...,0])
    def inverse(x):
        b=x.masked_fill(~m[...,None],float('nan')).flatten(1,2).nanmedian(1).values
        return anc.expm1()/b.expm1().clamp_min(1/48)
    def image(a,s):
        return encode((a.expm1()*s[:,None,None]).log1p(),anc.expand(len(a),-1),valid)
    f,q=inverse(smooth),inverse(coded)
    ff=image(smooth,f)
    if control:return torch.cat([p,ff,ff,ff,ff])
    return torch.cat([p,ff,image(coded,f),image(smooth,q),image(coded,q)])
def arm(seed,sample,key,dev):
    t0=time.perf_counter()
    p,d,t,c,w=[a.to(dev) for a in sample]
    _,b,v=inputs(p,d,dev)
    bg=b.expm1().clamp_min(1/48)
    anc=load(BASE/'radiometry'/f'stats_{seed}.pt')[0].to(dev)
    target=to_frame(t,d).reshape(-1,2,2).transpose(1,2)
    torch.manual_seed(seed+9911)
    n=newnet(dev);opt,sch=initopt(n,dev)
    gen=torch.Generator().manual_seed(seed+2291)
    levels=2**(4*torch.rand((EPOCHS,len(d),2),generator=gen).to(dev))
    z=(torch.arange(32,device=dev)+.5)/16-1
    ring=torch.maximum(z.abs()[:,None],z.abs()[None,:])>=.6875
    hist=[]
    print('start',key,seed,dev,flush=True)
    for ep,batches in enumerate(orders(seed,len(d),dev)):
        if ep%2==0:guard(dev)
        acc=torch.zeros(5,device=dev)
        for ix in batches:
            x=five(p[ix],c[ix],w[ix],bg[ix],v[ix],anc,ring,levels[ep,ix],key=='clean5')
            pred,_=n.relative(x,d[ix].repeat(5,1))
            raw,ff,qf,fq,qq=pred.chunk(5)
            # Give the raw view 1/2 of supervised mass, independently of the number of controls.
            gt=target[ix]
            task=.5*(lossfn(raw,gt)+lossfn(pred[len(ix):],gt.repeat(4,1,1)))
            def rho(x,y):return F.smooth_l1_loss(x,y,beta=.05)
            anchor=rho(raw,ff)
            mix=rho(qq-fq,qf-ff)
            main=.25*(rho(ff,qf)+rho(ff,fq)+rho(qq,qf)+rho(qq,fq))
            perm=rho(qq-fq,(qf-ff).roll(1,0))
            extra={'joint':0.,'interaction':mix,'unpaired':perm,'main_effects':main,'clean5':0.}[key]
            loss=task+.25*anchor+.5*extra
            step(n,opt,loss)
            acc+=torch.stack([task,anchor,mix,main,perm]).detach()*len(ix)
        sch.step();hist.append((acc/len(d)).tolist())
        if ep%8==7:print(seed,key,ep+1,dev,hist[-1],flush=True)
    write_net(n,key,seed,dev,hist,time.perf_counter()-t0)
def execute():
    for seed in SEEDS:
        need=[m for m in ARMS20 if not fname(m,seed).exists()]
        if not need:continue
        sample=prepare(seed)
        for key in need:
            if torch.cuda.is_initialized():torch.cuda.empty_cache()
            try:
                dev=choose_device()
                if dev=='cuda' and free_gpu()[0]>7200:torch.cuda.set_per_process_memory_fraction(.29)
                arm(seed,sample,key,dev)
            except (InterruptedError,torch.cuda.OutOfMemoryError):
                print('shared GPU busy, returning this arm to CPU',flush=True)
                torch.cuda.empty_cache()
                arm(seed,sample,key,'cpu')
        del sample
    strictprobe.ARMS=ARMS20+('nobin',)
    strictprobe.main('coupling')
    import coupling_review
    coupling_review.review()
if __name__=='__main__':execute()
