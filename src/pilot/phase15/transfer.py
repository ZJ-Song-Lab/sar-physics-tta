"""Phase 16. SAR local ranks and the role of co-polarized clutter samples."""
from shared import *
import additional
OUT=BASE/'transfer'
OUT.mkdir(exist_ok=True)
ARMS={'z':'aux_direct','rank_all':'aux_direct','rank_ring':'aux_direct',
      'joint':'aux_direct','null':'aux_direct','joint_gain':'aux_gain','joint_shuffle':'aux_shuffle'}
def tensor_kind(arm):return arm.split('_')[0] if arm.startswith('joint') else arm
def path(seed,arm):return OUT/arm/f'aux_{seed}_{ARMS[arm]}.pt'
def encode(p,d,seed,dev):
    # Construct each empirical reference population before the training intervention.
    gen=torch.Generator(device=dev).manual_seed(seed+8207)
    z=(torch.arange(32,device=dev)+.5)/16-1
    ring=torch.maximum(z.abs()[:,None],z.abs()[None,:]).flatten()>=.6875
    result={k:[] for k in ('z','rank_all','rank_ring','joint','null')}
    for x,b in zip(p.split(32),d.split(32)):
        b=b.to(dev)
        loc=4*(b[:,:2]+b[:,2:4])[:,:,None]+8*(b[:,2:4]-b[:,:2])[:,:,None]*z
        valid=(loc>=.5)&(loc<=511.5)
        v=(valid[:,0,None,:]&valid[:,1,:,None]).flatten(1)
        a=x[...,:2].to(dev).float().flatten(1,2)
        count=v.sum(1,keepdim=True).unsqueeze(-1).clamp_min(1)
        mu=(a*v[:,:,None]).sum(1,keepdim=True)/count
        sd=(((a-mu).square()*v[:,:,None]).sum(1,keepdim=True)/count).sqrt().clamp_min(.001)
        score=((a-mu)/sd).clamp(-5,5)
        pos=score.relu()
        def put(k,h):
            y=torch.cat(h,2)*v[:,:,None]
            result[k].append(y.view(-1,32,32,8).half())
        put('z',[score,score.tanh(),pos.amin(2,keepdim=True),pos.amax(2,keepdim=True),pos])
        for subset in ('rank_all','rank_ring'):
            ref=v if subset=='rank_all' else v&ring
            # Border proposals with no valid ring fall back to the complete valid window.
            ref=torch.where(ref.any(1,keepdim=True),ref,v)
            n=ref.sum(1,keepdim=True)
            idx=torch.argsort((~ref).int(),1)
            r=idx[:,:int(n.max())]
            valid_ref=torch.arange(r.size(1),device=dev)[None,:]<n
            def above(j):
                refvals=a[:,:,j].gather(1,r)[:,None,:]
                query=a[:,:,j,None]
                # Ties use a half weight in each marginal comparison.
                return ((refvals>query).float()+.5*(refvals==query).float())*valid_ref[:,None,:]
            u=above(0);w=above(1)
            den=(n+1).unsqueeze(-1)
            tail=(torch.stack([u.sum(2),w.sum(2)],2)+.5)/den
            rarity=-tail.log10()
            prefix=[1-tail,rarity,rarity.amin(2,keepdim=True),rarity.amax(2,keepdim=True)]
            put(subset,prefix+[rarity])
            if subset=='rank_ring':
                # Permutation is common to all query pixels of a particular window.
                order=(torch.rand(valid_ref.shape,device=dev,generator=gen)+2*(~valid_ref)).argsort(1)
                for k,y in [('joint',w),('null',w.gather(2,order[:,None,:].expand_as(w)))]:
                    both=((u*y).sum(2,keepdim=True)+.5)/den
                    put(k,prefix+[-both.log10(),(both/tail.prod(2,keepdim=True)).log10()])
            del u,w
    for k in result:
        result[k]=torch.cat(result[k])
        assert result[k].isfinite().all()
    return result
def train(seed,dev):
    missing=[k for k in ARMS if not path(seed,k).is_file()]
    if not missing:return
    p,d,t,f=train_data(seed)
    print('prepare',dev,seed,len(p),flush=True)
    enc=encode(p,d,seed,dev)
    prior=additional.RUN
    try:
        for k in missing:
            print('arm',k,seed,dev,flush=True)
            additional.RUN=OUT/k
            additional.RUN.mkdir(exist_ok=True)
            additional.train(enc[tensor_kind(k)],d,t,seed,dev,[ARMS[k]])
    finally:additional.RUN=prior
@torch.inference_mode()
def infer(seed,dev):
    nets={}
    for k in ARMS:
        net=additional.AxialCNN()
        net.load_state_dict(load(path(seed,k))['state'])
        nets[k]=net.eval().to(dev,memory_format=torch.channels_last)
    for sp in ('new','blind','external'):
        check(dev)
        for pol,item in read(sp,seed).items():
            dest=OUT/f'pred_{seed}_{sp}_{pol}.npz'
            if dest.is_file():continue
            d=item['d'].to(dev)
            enc=encode(item['p'],item['d'],seed,dev)
            boxes={}
            for k,n in nets.items():
                pred=torch.cat([n(x,b) for x,b in zip(enc[tensor_kind(k)].split(256),d.split(256))])
                assert pred.isfinite().all() and pred.shape==(len(d),4)
                boxes[k]=pred.cpu().numpy()
            tmp=dest.with_suffix('.partial')
            with tmp.open('wb') as file:np.savez_compressed(file,**boxes)
            tmp.replace(dest)
            print('inferred',dev,seed,sp,pol,len(d),flush=True)
            del enc
if __name__=='__main__':
    for seed in SEEDS:
        safe(lambda dev:train(seed,dev))
        safe(lambda dev:infer(seed,dev))

