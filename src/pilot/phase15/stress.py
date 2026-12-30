"""Label-free post-ROI gain sweep. Paired box drift, not AP. No new training."""
from exposure import AxialCNN,ROOT17,OUT,inputs,path
from shared import *
import math,csv
def repr8(x,c,v):
    delta=(x-c[:,None,None]).clamp(-3,5)
    u=((delta-.12)/2).clamp(0,1)
    return (torch.cat([x-4.5,delta,u.amin(3,keepdim=True),u.amax(3,keepdim=True),u],3)*v).half()
@torch.inference_mode()
def process(seed,sp,dev):
    paths={'frozen':RUN/f'aux_{seed}_aux_direct.pt','consistent':OUT/f'consistent_{seed}.pt','ratio':path(seed,'ratio')}
    nets={}
    for k,r in paths.items():
        n=AxialCNN();n.load_state_dict(load(r)['state'])
        nets[k]=n.eval().to(dev,memory_format=torch.channels_last)
    def call(name,p,d):
        return torch.cat([nets[name](q,b) for q,b in zip(p.split(512),d.split(512))])
    anchor=load(ROOT17/f'stats_{seed}.pt')[0].to(dev)
    records=[]
    data=read(sp,seed)
    for pol,item in data.items():
        d=item['d'].to(dev)
        x,c,v=inputs(item['p'],d,dev)
        amp=x.expm1();bg=c.expm1()
        for kind in ('common','vh_only'):
            for step in range(11):
                if step%5==0:check(dev)
                factor=2.**(-step)
                gains=c.new_tensor([factor if kind=='common' else 1.,factor])
                a=amp*gains
                b=bg*gains
                plain=repr8(a.log1p(),b.log1p(),v)
                mult=anchor.expm1()/b.clamp_min(1/48)
                normalized=repr8((a*mult[:,None,None]).log1p(),(b*mult).log1p(),v)
                flag=(b<1).all(1)
                chosen=torch.where(flag[:,None,None,None],normalized,plain)
                orig=call('frozen',plain,d)
                corrected=call('frozen',normalized,d)
                ratio=call('ratio',normalized,d)
                outputs=dict(original=orig,always_corrected=corrected,conditional=torch.where(flag[:,None],corrected,orig),
                             ratio=ratio,experts=torch.where(flag[:,None],ratio,orig),consistent=call('consistent',chosen,d))
                if step==0:reference=outputs
                for k,out in outputs.items():
                    drift=(out-reference[k]).abs().mean(1)*8
                    records.append(dict(seed=seed,split=sp,pol=pol,mode=k,kind=kind,step=step,amplitude=factor,
                                    candidates=len(d),trigger=float(flag.float().mean()),floor=float((b<1/48).any(1).float().mean()),
                                    mae_px=float(drift.mean()),q90_px=float(drift.quantile(.9)),device=dev))
                del outputs,plain,normalized,chosen
        print(seed,sp,pol,len(d),dev,flush=True)
    return records
if __name__=='__main__':
    rows=[]
    for seed in SEEDS:
        for sp in ('new','blind'):
            rows.extend(safe(lambda dev:process(seed,sp,dev)))
    assert len(rows)==5*2*2*2*11*6 and all(np.isfinite(r['mae_px']) for r in rows)
    with (BASE/'stress.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
