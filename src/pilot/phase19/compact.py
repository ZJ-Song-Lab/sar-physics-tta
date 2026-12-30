"""Bounded-memory evaluation with the same inputs and batch lengths, for a shared laptop GPU."""
import functools
from join import *
import reference,train
import subprocess
reference.anchor=train.anchor=functools.lru_cache(maxsize=5)(reference.anchor)
@torch.inference_mode()
def compact(seed):
    dev='cuda'
    torch.cuda.set_per_process_memory_fraction(.10)
    where=HERE/'preds'
    nets={k:loadnet(k,seed,dev) for k in CONTROLS}
    pair=loadpair(seed,dev)
    for sp in SP:
        for pol,(p,d,full,ref) in data(seed,sp):
            dest=where/f'pred_{seed}_{sp}_{pol}.npz'
            if dest.exists():continue
            if int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).splitlines()[0])<405:return
            out=earlier(seed,sp,pol)
            assert torch.equal(full[full[:,:,4]>=.05],d)
            vals=defaultdict(list)
            diag=defaultdict(list)
            for i in range(0,len(d),192):
                q=slice(i,i+192)
                item=(p[q],d[q],None,ref[q])
                dd=d[q].to(dev)
                for k,n in nets.items():
                    x=mapped(item,k,seed,dev) if k not in ('common','independent') else encode(*inputs(p[q],dd,dev))
                    vals[k].append(n(x,dd).cpu())
                x,f,fall=pack(item,seed,dev)
                for a,b,c in zip(x.split(64),dd.split(64),f.split(64)):
                    pts,w=infer(pair,a,b,c)
                    diag['p'].append(pts.cpu());diag['w'].append(w.cpu())
                diag['fallback'].append(fall.cpu())
            diag={k:torch.cat(v) for k,v in diag.items()}
            out.update({k:torch.cat(v).numpy() for k,v in vals.items()})
            out.update({k:v.numpy() for k,v in combine(diag['p'],diag['w']).items()})
            assert all(v.shape==(len(d),4) and np.isfinite(v).all() for v in out.values())
            if dest.exists():continue
            np.savez_compressed(HERE/'diagnostics'/dest.name,**{k:v.numpy() for k,v in diag.items()})
            tmp=dest.with_suffix('.compact')
            with tmp.open('wb') as fp:np.savez(fp,**out)
            tmp.replace(dest)
            print('compact',seed,sp,pol,len(out),flush=True)
if __name__=='__main__':
    assert all(transfer('interim19',n,3407) for n in ('common','independent','regret'))
    compact(3407)
