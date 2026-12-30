"""Paired training: emulate a coarser log digitizer on the sampled chip before correcting exposure."""
from common import *
from exposure import views
from benchmark import free_gpu
SCHEMES=('ideal','codes','teach','reverse')
def guard(dev):
    if dev=='cuda' and free_gpu()[0]<2950:raise InterruptedError('yield to existing job')
def choose_device():
    if torch.cuda.is_available() and free_gpu()[0]>5150:
        torch.cuda.set_per_process_memory_fraction(.23)
        return 'cuda'
    return 'cpu'
def train_codes(sample,mode,seed,dev):
    p,d,t,_=sample
    d=d.to(dev);t=t.to(dev)
    x,b,v=inputs(p,d,dev)
    amp=x.expm1();bg=b.expm1().clamp_min(1/48)
    raw,ideal,_=views(p,d,seed,dev)
    anc=load(BASE/'radiometry'/f'stats_{seed}.pt')[0].to(dev)
    target=to_frame(t,d).reshape(-1,2,2).transpose(1,2)
    torch.manual_seed(seed+9911)
    n=newnet(dev);opt,sch=initopt(n,dev)
    # One to sixteen quantization levels up to the background in each channel.
    u=torch.rand((EPOCHS,len(d),2),generator=torch.Generator().manual_seed(2291+seed)).to(dev)
    levels=2**(4*u)
    t0=time.perf_counter();hist=[]
    print('start',mode,seed,dev,flush=True)
    for ep,batches in enumerate(orders(seed,len(d),dev)):
        if ep%3==0:guard(dev)
        acc=torch.zeros(2,device=dev)
        for ix in batches:
            if mode=='ideal':
                alt=ideal[ix]
            else:
                level=levels[ep,ix]
                gain=(level/24).expm1()/bg[ix]
                q=(24*(amp[ix]*gain[:,None,None]).log1p()).round().clamp(0,255)
                # Map back to the calibration anchor using the *quantized* background.
                scale=anc.expm1()/(level.round()/24).expm1()
                corrected=((q/24).expm1()*scale[:,None,None]).log1p()
                alt=encode(corrected,anc.expand(len(ix),-1),v[ix])
            pred,_=n.relative(torch.cat([raw[ix],alt]),d[ix].repeat(2,1))
            original,coarse=pred.chunk(2)
            truth=target[ix]
            task=lossfn(pred,truth.repeat(2,1,1))
            if mode=='teach':original=original.detach()
            if mode=='reverse':coarse=coarse.detach()
            align=F.smooth_l1_loss(original,coarse,beta=.05)
            step(n,opt,task+.25*align)
            acc+=torch.stack([task.detach(),align.detach()])*len(ix)
        sch.step();hist.append((acc/len(d)).tolist())
    write_net(n,mode,seed,dev,hist,time.perf_counter()-t0)
if __name__=='__main__':
    for seed in SEEDS:
        need=[m for m in SCHEMES if not fname(m,seed).exists()]
        if not need:continue
        sample=train_data(seed)
        for k in need:
            if torch.cuda.is_initialized():torch.cuda.empty_cache()
            try:train_codes(sample,k,seed,choose_device())
            except (InterruptedError,torch.cuda.OutOfMemoryError):
                print('yield device',flush=True)
                torch.cuda.empty_cache()
                train_codes(sample,k,seed,'cpu')
        del sample
    import probe
    probe.ARMS=SCHEMES
    probe.main('codes')
