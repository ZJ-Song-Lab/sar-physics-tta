"""Run frozen candidate refinement. No fitting, no access to evaluation labels."""
from evidence import *
import controls,student,additional
def initialize(seed,dev):
    base=model(RUN/f'base_{seed}_-1.pt').to(dev,memory_format=torch.channels_last)
    plain={k:model(RUN/f'ctrl_{seed}_{k}.pt').to(dev,memory_format=torch.channels_last) for k in controls.MODES}
    n=Head();n.load_state_dict(load(PRE/'runs'/f'jitter_{seed}.pt'))
    plain['jitter']=n.eval().to(dev,memory_format=torch.channels_last)
    return base,plain,student.load_students(seed,dev),additional.load_models(seed,dev),get_policy(seed,dev)
def batch_pair(net,x,b,m):
    v=torch.cat([x[None],x[None]*m[:,None]],0).flatten(0,1)
    bb=b.repeat(5,1)
    q=absolute(net(v,bb),bb).clamp(0,64).view(5,-1,4)
    return torch.stack([q[0],q[1:].permute(1,0,2).diagonal(dim1=1,dim2=2)],1)
def single_gain(net,policy,x,b,m):
    q=batch_pair(net,x,b,m)
    g,e,mat=features(x,b,q)
    f=torch.cat([g,e,mat],2)
    n,mu,sd=policy
    # Single arm equivalent to the batched value network, without the other ablations.
    z=transform(f,mu[2],sd[2])
    for k,(w,bias) in enumerate(zip(n.w,n.b)):
        z=z@w[2]+bias[2]
        if k<2:z=F.silu(z)
    return fuse(q,(z.squeeze(2)/.15).sigmoid())
@torch.inference_mode()
def benchmark(nets,x,b,dev):
    x=x[:128].to(dev);b=b[:128].to(dev)
    base,plain,stu,aux,policy=nets
    m=masks().to(dev)
    funcs={'full':lambda:absolute(base(x,b),b).clamp(0,64),
           'gain':lambda:single_gain(base,policy,x,b,m),
           'stu_gain_kd':lambda:stu['stu_gain_kd'](x,b)[0],
           'aux_gain':lambda:aux['aux_gain'](x,b)}
    def num(net):return sum(v.numel() for v in net.parameters())
    sizes=dict(full=num(base),gain=num(base)+num(policy[0])//len(ARMS),stu_gain_kd=num(stu['stu_gain_kd']),aux_gain=num(aux['aux_gain']))
    report=dict(device=torch.cuda.get_device_name() if dev=='cuda' else 'cpu',batch=len(x),params=sizes,timing={})
    def sync():
        if dev=='cuda':torch.cuda.synchronize()
    for k,fn in funcs.items():
        for _ in range(10):fn()
        sync()
        ts=[]
        for _ in range(7):
            start=time.perf_counter()
            for _ in range(30):fn()
            sync();ts.append(1000*(time.perf_counter()-start)/30)
        report['timing'][k]=dict(ms_per_batch=float(np.median(ts)),ms_all=ts)
    (BASE/'latency.json').write_text(json.dumps(report,indent=1))
@torch.inference_mode()
def infer(nets,v,seed,dev):
    base,plain,stu,aux,policy=nets
    n,mu,sd=policy
    x=v['p'].to(dev);b=v['d'].to(dev)
    m=masks().to(dev)
    q=torch.cat([batch_pair(base,a,r,m) for a,r in zip(x.split(96),b.split(96))])
    f=featurize(x,b,q,seed,dev)
    y=n(transform(f,mu,sd))
    outputs=variants(q,y)
    del f
    for k,net in plain.items():
        outputs[k]=torch.cat([absolute(net(controls.view(a,k),r),r).clamp(0,64) for a,r in zip(x.split(256),b.split(256))])
    for k,net in stu.items():
        outputs[k]=torch.cat([net(a,r)[0] for a,r in zip(x.split(256),b.split(256))])
    for k,net in aux.items():
        outputs[k]=torch.cat([net(a,r) for a,r in zip(x.split(256),b.split(256))]).clamp(0,64)
    return {k:o.float().cpu().numpy() for k,o in outputs.items()}
def run(seed,dev):
    nets=initialize(seed,dev)
    for sp in ('new','blind','external'):
        if all((RUN/f'pred_{seed}_{sp}_{k}.npz').exists() for k in ('vv','vh')):continue
        check(dev)
        data=read(sp,seed)
        for pol,v in data.items():
            if seed==3407 and sp=='new' and pol=='vv':benchmark(nets,v['p'],v['d'],dev)
            path=RUN/f'pred_{seed}_{sp}_{pol}.npz'
            if path.exists():continue
            out=infer(nets,v,seed,dev)
            assert all(vv.shape==(len(v['d']),4) and np.isfinite(vv).all() for vv in out.values())
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as f:np.savez_compressed(f,**out)
            tmp.replace(path)
            print(seed,sp,pol,len(v['d']),dev,len(out),path.stat().st_size,flush=True)
        del data
if __name__=='__main__':
    for seed in SEEDS:safe(lambda dev:run(seed,dev))

