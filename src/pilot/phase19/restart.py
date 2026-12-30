"""Fresh paired refiner restarts. Keep the proposal seed, data and frozen thresholds fixed."""
from lattice import *
from statistics19 import getrows,paired,save as save_csv,splits
import strictprobe
MODELS=('jensen','curvature','variance','scrambled','nobin')
REPS=(1,2,3)
def run_arm(seed,sample,mode,dev,rep):
    t0=time.perf_counter()
    p,d,t,corner,w=[a.to(dev) for a in sample]
    _,b,v=inputs(p,d,dev)
    bg=b.expm1().clamp_min(1/48)
    label=f'init{rep}_{mode}'
    detail=targets(corner,w,v,bg)[mode] if mode!='nobin' else None
    rs=seed+rep*100003
    anc=load(BASE/'radiometry'/f'stats_{seed}.pt')[0].to(dev)
    target=to_frame(t,d).reshape(-1,2,2).transpose(1,2)
    torch.manual_seed(rs+9911)
    n=newnet(dev);opt,sch=initopt(n,dev)
    gen=torch.Generator().manual_seed(rs+2291)
    levels=2**(4*torch.rand((EPOCHS,len(d),2),generator=gen).to(dev))
    z=(torch.arange(32,device=dev)+.5)/16-1
    ring=torch.maximum(z.abs()[:,None],z.abs()[None,:])>=.6875
    hist=[]
    print('start',mode,seed,dev,flush=True)
    for ep,batches in enumerate(orders(rs,len(d),dev)):
        if ep%3==0:guard(dev)
        acc=torch.zeros(3,device=dev)
        for ix in batches:
            g=(levels[ep,ix]/24).expm1()/bg[ix]
            alt=intervene('nobin',corner[ix],w[ix],g,v[ix],anc,ring,None)
            pred,aux=n.relative(torch.cat([p[ix],alt]),d[ix].repeat(2,1))
            task=lossfn(pred,target[ix].repeat(2,1,1))
            align=F.smooth_l1_loss(*pred.chunk(2),beta=.05)
            teach=task.new_zeros(()) if detail is None else F.smooth_l1_loss(aux.tanh(),detail[ix].repeat(2,1),beta=.20)
            step(n,opt,task+.25*align+.10*teach)
            acc+=torch.stack([task.detach(),align.detach(),teach.detach()])*len(ix)
        sch.step();hist.append((acc/len(d)).tolist())
    write_net(n,label,seed,dev,hist,time.perf_counter()-t0)
def review():
    contrasts=[]
    repl=[]
    for sp in splits:
        for suffix in ('','_ratio','_raw'):
            vals={k:np.stack([getrows('restart'+str(r)+'/all_scores.csv')[sp,f'init{r}_{k}'+suffix] for r in REPS]) for k in MODELS}
            for k in MODELS[1:]:
                for i,r in enumerate(REPS):
                    for line in paired(vals['jensen'][i],vals[k][i],'jensen'+suffix,k+suffix,sp):
                        repl.append(dict(restart=r,**line))
                contrasts.extend(paired(vals['jensen'].mean(0),vals[k].mean(0),'jensen'+suffix,k+suffix,sp))
    save_csv(HERE/'restart_means.csv',contrasts)
    save_csv(HERE/'restart_details.csv',repl)
    # The independent unit here is the proposal seed, never the product of seeds and repeats.
    selected=[r for r in contrasts if r['method']=='jensen' and r['metric']=='map5095' and r['split']=='external']
    assert len(selected)==4
    passed=all(r['delta']>0 and r['wins']>=4 for r in selected)
    review=dict(external_screen=bool(passed),test_set='development only',control_count=4,seeds=5,fresh_restarts=3)
    (HERE/'restart_review.json').write_text(json.dumps(review,indent=2))
    print(review,flush=True)
def main():
    for rep in REPS:
        for seed in SEEDS:
            needed=[k for k in MODELS if not fname(f'init{rep}_{k}',seed).is_file()]
            if not needed:continue
            sample=prepare(seed)
            for k in needed:
                if torch.cuda.is_initialized():torch.cuda.empty_cache()
                try:run_arm(seed,sample,k,choose_device(),rep)
                except (InterruptedError,torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                    run_arm(seed,sample,k,'cpu',rep)
            del sample
        strictprobe.ARMS=tuple(f'init{rep}_{k}' for k in MODELS)
        strictprobe.main('restart'+str(rep))
        assert (HERE/('restart'+str(rep))/'averages.csv').is_file()
    review()
if __name__=='__main__':main()
