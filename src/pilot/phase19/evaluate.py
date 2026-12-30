"""Freeze predictions before scoring. All inputs and reference blocks are label-free."""
from train import *
from archived import earlier
from exposure import views
from counterfactual import ARMS
from collections import defaultdict
CONTROLS=('scene','low','blend','common','independent')
SP=('new','blind','external','rescaled')
@torch.inference_mode()
def process(seed,sp,pol,sample,dev,where,what):
    p,d,full,ref=sample
    assert torch.equal(full[full[:,:,4]>=.05],d)
    d=d.to(dev)
    dest=where/f'pred_{seed}_{sp}_{pol}.npz'
    out=dict(np.load(dest)) if dest.exists() else {}
    def run(net,a):
        return torch.cat([net(z,q) for z,q in zip(a.split(192),d.split(192))]).cpu().numpy()
    if what=='factor':
        a,b,mask=views(p,d,seed,dev)
        for name in ARMS:
            if name in out:continue
            n=loadnet(name,seed,dev)
            out[name]=run(n,torch.where(mask[:,None,None,None],b,a))
            out[name+'_ratio']=run(n,b)
    else:
        out.update(earlier(seed,sp,pol))
        for name in CONTROLS:
            if name in out:continue
            if not fname(name,seed).is_file():continue
            a=encode(*inputs(p,d,dev)) if name in ('common','independent') else mapped(sample,name,seed,dev)
            out[name]=run(loadnet(name,seed,dev),a)
        if 'regret' not in out and fname('regret',seed).exists():
            pair=loadpair(seed,dev)
            f_all=[];p_all=[];w_all=[]
            for i in range(0,len(d),64):
                sl=slice(i,i+64)
                x,f,fall=pack((p[sl],d[sl],None,ref[sl]),seed,dev)
                vals,weights=infer(pair,x,d[sl],f)
                p_all.append(vals.cpu());w_all.append(weights.cpu());f_all.append(fall.cpu())
            ps,ws=torch.cat(p_all),torch.cat(w_all)
            out.update({k:v.numpy() for k,v in combine(ps,ws).items()})
            diag=where.parent/'diagnostics'
            diag.mkdir(exist_ok=True)
            np.savez_compressed(diag/dest.name,p=ps.numpy(),w=ws.numpy(),fallback=torch.cat(f_all).numpy())
    assert all(v.shape==(len(d),4) and np.isfinite(v).all() for v in out.values())
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as fp:np.savez(fp,**out)
    tmp.replace(dest)
    print(seed,sp,pol,dev,len(d),len(out),flush=True)
def main(what='reference',seeds=SEEDS):
    start()
    where=HERE/('factor_preds' if what=='factor' else 'preds')
    where.mkdir(exist_ok=True)
    for seed in seeds:
        req=set(ARMS if what=='factor' else (*CONTROLS,'regret'))
        if what=='factor' and not all(fname(k,seed).is_file() for k in req):continue
        for sp in SP:
            for pol,sample in data(seed,sp):
                path=where/f'pred_{seed}_{sp}_{pol}.npz'
                if path.exists():
                    with np.load(path) as old:
                        if req.issubset(old.files):continue
                safe(lambda dev:process(seed,sp,pol,sample,dev,where,what))
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'reference',list(map(int,sys.argv[2:])) or SEEDS)

