"""After-the-fact diagnostics. No GT-dependent candidate can enter detection AP."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
from score19 import *
from scipy.stats import spearmanr
def diagnostic(s,p,pol):
    fn=HERE/'diagnostics'/f'pred_{s}_{p}_{pol}.npz'
    if not fn.exists():return
    full,labels,_=inputs(s,p,pol)
    gt=[np.asarray(r['boxes'],np.float64).reshape(-1,4) for r in labels]
    keep=full[:,:,4]>=.05
    d=full[keep]
    ix,truth=scorer.frozen_matches(d,np.where(keep)[0],gt)
    with np.load(fn) as f:
        v=f['p'][ix];w=f['w'][ix];fb=f['fallback']
    assert v.shape==w.shape==(len(truth),5,4)
    assert np.allclose(w.sum(1),1,atol=1e-6)
    scale=8 if p in ['new','blind'] else 4
    err=np.abs(v.mean(1)-truth)*scale
    sd=v.std(1)*scale
    e=np.abs((v*w).sum(1).clip(0,64)-truth)*scale
    r=np.abs((v*w[:,[4,0,1,2,3]]).sum(1).clip(0,64)-truth)*scale
    oracle=np.abs(v-truth[:,None]).min(1)*scale
    size=np.tile(d[ix,2:4]-d[ix,:2],(1,2))*scale
    return dict(seed=s,split=p,pol=pol,selected=len(d),fallback=int(fb.sum()),matched=len(ix),
                mean_weight_max=w.max(1).mean(),mean_abs_departure=np.abs(w-.2).mean(),
                spread_px=sd.mean(),rho=spearmanr(sd.ravel(),err.ravel()).statistic,
                relative_rho=spearmanr((sd/size).ravel(),(err/size).ravel()).statistic,
                uniform_px=err.mean(),regret_px=e.mean(),rotated_px=r.mean(),oracle_px=oracle.mean())
if __name__=='__main__':
    results=[v for s in SEEDS for p in SPLITS for pol in POLS if (v:=diagnostic(s,p,pol))]
    export(HERE/'mechanism.csv',list(results[0]),results)
    for p in SPLITS:
        rows=[r for r in results if r['split']==p]
        if not rows:continue
        print(p,len(rows),sum(r['fallback'] for r in rows),sum(r['matched'] for r in rows),
              *(f'{np.mean([r[k] for r in rows]):.6f}' for k in list(rows[0])[6:]))

