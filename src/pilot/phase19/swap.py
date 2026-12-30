"""Identification diagnostic. Intervene on the sampled numerator and the ring normalizer independently."""
from precision_cross import *
from archived import _full
from collections import defaultdict
def gpu():
    return choice()
@torch.inference_mode()
def swap(seed,samples,d,net,dev):
    anc=load(BASE/'radiometry'/f'stats_{seed}.pt')[0].to(dev)
    val=defaultdict(list)
    for ix in range(0,len(d),192):
        sl=slice(ix,ix+192)
        b=d[sl].to(dev)
        u=[inputs(p[sl],b,dev) for p in samples]
        for i,j in product(range(2),repeat=2):
            x,_,v=u[i];bg=u[j][1]
            gain=anc.expm1()/bg.expm1().clamp_min(1/48)
            corr=encode((x.expm1()*gain[:,None,None]).log1p(),anc.expand(len(b),-1),v)
            for k,n in net.items():
                val['QF'[i]+'QF'[j],k].append(n.to(dev,memory_format=torch.channels_last)(corr,b).cpu())
    return {k:torch.cat(z).numpy() for k,z in val.items()}
def main_swap():
    path=HERE/'swap.csv'
    rec=list(csv.DictReader(path.open())) if path.is_file() else []
    done={(int(r['seed']),r['split'],r['pol']) for r in rec}
    assert len(rec)==12*len(done)
    fp,gt=original();q=fp.round().clamp(0,255)
    for seed in SEEDS:
        nets={k:n for k,n in models(seed) if k in ('ideal','nobin','pregrid')}
        for sp,pol in product(('external','rescaled'),('vv','vh')):
            if (seed,sp,pol) in done:continue
            full=_full(seed,sp,pol)
            mask=full[:,:,4]>=.05
            d=torch.from_numpy(full[mask]);ix=torch.from_numpy(np.where(mask)[0]).long()
            samples=[render(s,ix,d) for s in (q,fp)]
            dev=gpu()
            try:y=swap(seed,samples,d,nets,dev)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache();dev='cpu';y=swap(seed,samples,d,nets,dev)
            for (pair,k),pred in y.items():
                z,bad=scores.replace_boxes(full,mask,pred,False)
                ap=scores.score([v[v[:,4]>0] for v in z],gt)
                rec.append(dict(seed=seed,split=sp,pol=pol,mode=k,pair=pair,device=dev,invalid=bad,**ap))
            print(seed,sp,pol,len(rec),dev,flush=True)
            export(path,list(rec[0]),rec)
            if dev=='cuda':torch.cuda.empty_cache()
    assert len(rec)==240
if __name__=='__main__':
    main_swap()
