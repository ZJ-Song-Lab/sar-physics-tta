"""Strict nested cross-fitting audit. All stages of soft targets exclude their scene fold."""
from evidence import *
import fit,student
NEST=BASE/'nested'
NEST.mkdir(exist_ok=True)

def train(seed,dev):
    if all((NEST/f'{k}_{seed}.pt').exists() for k in student.MODES):return
    p,d,t,f=train_data(seed)
    q=oof(seed,f)
    # Train 3 inner models. Each only sees one scene group and scores the other two.
    single=[]
    old=fit.RUN
    try:
        for j in range(3):
            fit.RUN=NEST/f'train_only_{j}'
            fit.RUN.mkdir(exist_ok=True)
            path=fit.RUN/f'base_{seed}_0.pt'
            mask=(f==j).long()
            if not path.is_file():fit.fit((p,d,t,mask),seed,0,dev)
            rec=load(path)
            assert torch.equal(rec['hold'],torch.where(f!=j)[0])
            assert rec['n']==int((f==j).sum())
            a=torch.full_like(q,float('nan'));a[rec['hold']]=rec['q']
            single.append(a)
    finally:fit.RUN=old
    targets=torch.full_like(t,float('nan'))
    for outer in range(3):
        check(dev)
        remaining=sorted({0,1,2}-{outer})
        ia,ib=remaining
        aux=q.clone()
        # For outer A, B predictions use only C training, C predictions only B.
        aux[f==ia]=single[ib][f==ia]
        aux[f==ib]=single[ia][f==ib]
        sel=torch.where(f!=outer)[0];held=torch.where(f==outer)[0]
        assert aux.isfinite().all()
        x=featurize(p[sel],d[sel],aux[sel],seed,dev)
        n,mu,sd=fit_value(x,d[sel],t[sel],aux[sel],torch.arange(len(sel)),seed,dev)
        xf=featurize(p[held],d[held],q[held],seed,dev)
        with torch.no_grad():
            targets[held]=n(transform(xf,mu,sd))[2].cpu().clamp(-4,4)
        del n,x,xf
    assert targets.isfinite().all()
    tb=fuse(q,(targets/.15).sigmoid())
    save(dict(gain=targets,box=tb,fold=f,seed=seed),NEST/f'target_{seed}.pt')
    student.train_students(p,d,t,tb,targets,seed,dev)
@torch.inference_mode()
def predict(seed,dev):
    nets=student.load_students(seed,dev)
    for sp in ('new','blind','external'):
        check(dev)
        for pol,v in read(sp,seed).items():
            dest=NEST/f'pred_{seed}_{sp}_{pol}.npz'
            if dest.is_file():continue
            d=v['d'].to(dev);p=v['p'].to(dev)
            out={k:torch.cat([net(x,b)[0] for x,b in zip(p.split(256),d.split(256))]).cpu().numpy() for k,net in nets.items()}
            assert all(np.isfinite(a).all() for a in out.values())
            tmp=dest.with_suffix('.part')
            with tmp.open('wb') as s:np.savez_compressed(s,**out)
            tmp.replace(dest)
            print('nested',seed,sp,pol,dev,len(d),flush=True)
if __name__=='__main__':
    student.RUN=NEST
    for seed in SEEDS:
        safe(lambda dev:train(seed,dev))
        safe(lambda dev:predict(seed,dev))

