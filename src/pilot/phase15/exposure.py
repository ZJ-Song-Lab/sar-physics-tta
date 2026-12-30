"""Compare conditional input correction with matched two-view training."""
from shared import *
from radiometry import inputs,ROOT17,path
from additional import AxialCNN, BATCH, EPOCHS
import math
OUT=BASE/'exposure'
MODES=('clean2','dual','consistent')
OUT.mkdir(exist_ok=True)
def views(p,d,seed,dev):
    x,bg,v=inputs(p,d,dev)
    anchor=load(ROOT17/f'stats_{seed}.pt')[0].to(dev)
    use=(bg<math.log(2)).all(1)
    scale=anchor.expm1()/bg.expm1().clamp_min(1/48)
    a=(x.expm1()*scale[:,None,None,:]).log1p()
    delta=(a-anchor).clamp(-3,5)
    u=((delta-.12)/2).clamp(0,1)
    corrected=(torch.cat([a-4.5,delta,u.amin(3,keepdim=True),u.amax(3,keepdim=True),u],3)*v).half()
    return p.to(dev),corrected,use
def train(seed,dev):
    need=[m for m in MODES if not (OUT/f'{m}_{seed}.pt').exists()]
    if not need:return
    p,d,t,_=train_data(seed)
    raw,correct,flag=views(p,d,seed,dev)
    d=d.to(dev); t=t.to(dev)
    target=to_frame(t,d).reshape(-1,2,2).transpose(1,2)
    gen=torch.Generator().manual_seed(seed+8271)
    orders=[torch.randperm(len(d),generator=gen).to(dev).split(BATCH) for _ in range(EPOCHS)]
    for mode in need:
        check(dev)
        torch.manual_seed(seed+9911)
        n=AxialCNN().to(dev,memory_format=torch.channels_last)
        opt=torch.optim.AdamW(n.parameters(),lr=.002,weight_decay=.001,fused=dev=='cuda')
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,.00015)
        hist=[];start=time.perf_counter()
        second=raw if mode=='clean2' else correct
        weight=.25 if mode=='consistent' else 0.
        for epoch,order in enumerate(orders):
            if epoch%4==0:check(dev)
            total=torch.zeros((),device=dev)
            for ix in order:
                pred,_=n.relative(torch.cat([raw[ix],second[ix]]),d[ix].repeat(2,1))
                a,b=pred.chunk(2)
                loss=lossfn(pred,target[ix].repeat(2,1,1))+weight*F.smooth_l1_loss(a,b,beta=.05)
                opt.zero_grad(set_to_none=True)
                (64*loss).backward()
                torch._foreach_mul_([w.grad for w in n.parameters()],1/64)
                nn.utils.clip_grad_norm_(n.parameters(),3.)
                opt.step()
                total+=loss.detach()*len(ix)
            scheduler.step()
            hist.append(float(total)/len(d))
        assert np.isfinite(hist).all()
        sec=time.perf_counter()-start
        save(dict(seed=seed,mode=mode,loss=hist,n=len(d),seconds=sec,device=dev,state=n.cpu().state_dict()),OUT/f'{mode}_{seed}.pt')
        print('train',seed,mode,dev,round(sec,2),round(hist[-1],5),flush=True)
@torch.inference_mode()
def infer(seed,dev):
    refs={m:OUT/f'{m}_{seed}.pt' for m in MODES}
    refs.update(frozen=RUN/f'aux_{seed}_aux_direct.pt',ratio=path(seed,'ratio'))
    nets={}
    for k,p in refs.items():
        n=AxialCNN()
        n.load_state_dict(load(p)['state'])
        nets[k]=n.eval().to(dev,memory_format=torch.channels_last)
    for sp in ('new','blind','external'):
        check(dev)
        for pol,v in read(sp,seed).items():
            dest=OUT/f'pred_{seed}_{sp}_{pol}.npz'
            if dest.is_file():continue
            d=v['d'].to(dev)
            raw,correct,flag=views(v['p'],d,seed,dev)
            def evaluate(k,x):
                return torch.cat([nets[k](a,b) for a,b in zip(x.split(256),d.split(256))])
            out={}
            for m in (*MODES,'frozen'):
                a,b=evaluate(m,raw),evaluate(m,correct)
                out[m+'_orig']=a
                out[m+'_corr']=b
                out[m]=torch.where(flag[:,None],b,a)
            out['experts']=torch.where(flag[:,None],evaluate('ratio',correct),out['frozen_orig'])
            assert all(y.isfinite().all() for y in out.values())
            tmp=dest.with_suffix('.tmp')
            with tmp.open('wb') as s:np.savez_compressed(s,**{k:v.cpu().numpy() for k,v in out.items()})
            tmp.replace(dest)
            print('switch',seed,sp,pol,len(d),int(flag.sum()),dev,flush=True)
if __name__=='__main__':
    for seed in SEEDS:
        safe(lambda dev:train(seed,dev))
        safe(lambda dev:infer(seed,dev))

