from shared import *
def fit(data,seed,fold,dev):
    p,d,t,fid=data
    train=(fid!=fold).nonzero().flatten()
    hold=(fid==fold).nonzero().flatten()
    assert fold<0 or len(hold)>0
    torch.manual_seed(seed+9911)
    n=Head().to(dev,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(n.parameters(),lr=.002,weight_decay=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,18,.00015)
    m=masks().to(dev)
    gen=torch.Generator().manual_seed(seed+177)
    hist=[];tm=time.perf_counter()
    for ep in range(18):
        if ep%3==0:check(dev)
        n.train()
        tot=torch.zeros((),device=dev)
        for ix in train[torch.randperm(len(train))].split(128):
            x,b,g=[v[ix].to(dev) for v in (p,d,t)]
            edge=torch.randint(4,(len(x),),generator=gen).to(dev)
            y=n(torch.cat([x,x*m[edge]]),b.repeat(2,1))
            target=to_frame(g,b).view(-1,2,2).transpose(1,2).repeat(2,1,1)
            loss=lossfn(y,target)
            opt.zero_grad(set_to_none=True)
            (64*loss).backward()
            for w in n.parameters(): w.grad.mul_(1/64)
            torch.nn.utils.clip_grad_norm_(n.parameters(),3.)
            opt.step()
            tot+=loss.detach()*len(ix)
        hist.append(float(tot)/len(train));sch.step()
    assert np.isfinite(hist).all()
    q=paired(n.eval(),p[hold],d[hold],dev) if fold>=0 else None
    record=dict(state=n.cpu().state_dict(),fold=fold,seed=seed,n=len(train),hold=hold,q=q,loss=hist,device=dev,seconds=time.perf_counter()-tm)
    save(record,RUN/f'base_{seed}_{fold}.pt')
    print(seed,fold,dev,len(train),len(hold),round(hist[-1],4),round(record['seconds'],1),flush=True)
if __name__=='__main__':
    for seed in SEEDS:
        t=train_data(seed)
        for k in [0,1,2,-1]:
            if not (RUN/f'base_{seed}_{k}.pt').exists():safe(lambda dev:fit(t,seed,k,dev))
            if torch.cuda.is_initialized():torch.cuda.empty_cache()
        del t

