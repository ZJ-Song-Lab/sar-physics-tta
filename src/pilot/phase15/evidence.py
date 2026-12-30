"""Paired edge value prediction. Left, top, right, bottom in detector units."""
from shared import *
ARMS=('geom','echo','gain','permuted','direction','gate','box')
def strips(p):
    # shape [batch,side,depth,tangent,channel], depth 0 touches the boundary
    v=p[..., [2,3,6,7]].float()
    l=v[:,8:24].transpose(1,2)
    t=v[:,:,8:24]
    return (torch.stack([l[:,8:16],t[:,8:16],l[:,16:24].flip(1),t[:,16:24].flip(1)],1),
            torch.stack([l[:,:8].flip(1),t[:,:8].flip(1),l[:,24:],t[:,24:]],1))
def features(p,d,q):
    inside,outside=strips(p)
    sg=d.new_tensor([-1,-1,1,1])
    wh=(d[:,2:4]-d[:,:2]).repeat(1,2).clamp_min(.001)
    a,b=q.unbind(1)
    orient=torch.eye(4,device=d.device).expand(len(d),-1,-1)
    loc=torch.cat([d[:,:2],64-d[:,2:4]],1)
    vals=[wh.log(),wh[:,[1,0,3,2]].log(),d[:,4:].expand_as(a),loc/wh,
          loc.clamp(0,4),sg*(a-d[:,:4])/wh,sg*(b-d[:,:4])/wh,
          sg*(a-b)*8,(a-b).abs()*8,sg*(a-b)/wh]
    geom=torch.cat([torch.stack(vals,2),orient],2)
    echo=[];match=[]
    for depth in (1,3,6):
        vectors=[]
        for z in (inside,outside):
            z=z[:,:,:depth].mean(2)
            mean=z.mean(2,keepdim=True)
            echo.extend([mean.squeeze(2),z.amax(2),z.std(2)])
            vectors.append(F.normalize(z-mean,dim=2,eps=1e-5))
        u,v=vectors
        cost=torch.stack([(u*v.roll(k,2)).sum(2) for k in (0,-6,-3,3,6)],2)
        match.extend([cost.flatten(2),cost[:,:,0]-cost[:,:,1:].mean(2),cost[:,:,0]-cost[:,:,1:].amax(2)])
    return geom,torch.cat(echo,2),torch.cat(match,2)
@torch.no_grad()
def featurize(p,d,q,seed,dev):
    parts=[features(x.to(dev),b.to(dev),y.to(dev)) for x,b,y in zip(p.split(512),d.split(512),q.split(512))]
    g,e,m=[torch.cat(a) for a in zip(*parts)]
    r=torch.randperm(len(d),generator=torch.Generator().manual_seed(seed+747)).to(dev)
    f=torch.cat([g,e,m],2)
    assert f.isfinite().all()
    # Arm-specific masking with identical MLP dimensions and initialization.
    return torch.stack([F.pad(g,(0,e.size(2)+m.size(2))),F.pad(torch.cat([g,e],2),(0,m.size(2))),
                        f,torch.cat([g,e,m[r]],2),f,f,f])
class Multi(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.w=nn.ParameterList();self.b=nn.ParameterList()
        for i,j in [(c,64),(64,32),(32,1)]:
            a=nn.Linear(i,j)
            self.w.append(nn.Parameter(a.weight.T.contiguous().repeat(len(ARMS),1,1)))
            self.b.append(nn.Parameter(a.bias.repeat(len(ARMS),1,1)))
    def forward(self,x):
        n=x.shape[1]
        x=x.flatten(1,2)
        for k,(w,b) in enumerate(zip(self.w,self.b)):
            x=torch.baddbmm(b,x,w)
            if k<2:x=F.silu(x)
        return x.view(len(ARMS),n,4)
def oof(seed,fid):
    q=torch.zeros(len(fid),2,4); seen=torch.zeros_like(fid)
    for j in range(3):
        rec=load(RUN/f'base_{seed}_{j}.pt')
        ix=rec['hold']
        assert rec['seed']==seed and rec['fold']==j and rec['n']==len(fid)-len(ix)
        assert torch.equal(ix,torch.where(fid==j)[0])
        q[ix]=rec['q'];seen[ix]+=1
    assert (seen==1).all() and q.isfinite().all()
    return q
def transform(x,mu,sd):return ((x-mu)/sd).clamp(-6,6)
def fit_value(x,d,t,q,sel,seed,dev):
    torch.manual_seed(seed+429)
    sel=sel.to(dev)
    z=x[:,sel]
    mu=z.mean((1,2),keepdim=True);sd=z.std((1,2),keepdim=True).clamp_min(.001)
    z=transform(z,mu,sd)
    net=Multi(z.size(-1)).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.005,fused=dev=='cuda')
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,.0002)
    a,b=q.to(dev)[sel].unbind(1); t=t.to(dev)[sel];d=d.to(dev)[sel,:4]
    y=(8*((b-t).abs()-(a-t).abs())).clamp(-4,4)
    outward=((t-d)*d.new_tensor([-1,-1,1,1])>0).float()
    for ep in range(20):
        for ix in torch.randperm(len(sel),device=dev).split(256):
            pred=net(z[:,ix])
            loss=(pred[:4]-y[ix]).square().mean((1,2)).sum()
            loss+=F.binary_cross_entropy_with_logits(pred[4],outward[ix])
            gate=b[ix]+pred[5].sigmoid()*(a[ix]-b[ix])
            loss+=F.smooth_l1_loss((gate-t[ix])*8,torch.zeros_like(gate),beta=.1)
            loss+=(pred[6].mean(1)-y[ix].mean(1)).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        sch.step()
    assert loss.isfinite()
    return net.eval(),mu,sd
def fuse(q,w):
    a,b=q.unbind(1)
    return b+w*(a-b)
@torch.no_grad()
def variants(q,y):
    a,b=q.unbind(1)
    out=dict(full=a,hidden=b,equal=(a+b)/2)
    for i,k in enumerate(ARMS):
        v=y[i]
        if k=='box':v=v.mean(1,keepdim=True)
        w=v.sigmoid() if k in ('gate','direction') else (v/.15).sigmoid()
        out[k]=fuse(q,w)
    out['hard']=fuse(q,(y[2]>0).float())
    return out
def train(seed,dev):
    import student
    tm=time.perf_counter()
    p,d,t,fid=train_data(seed)
    q=oof(seed,fid)
    x=featurize(p,d,q,seed,dev)
    proxy=torch.zeros_like(t)
    for j in (0,1,2,-1):
        check(dev)
        fit=torch.where(fid!=j)[0]; hold=torch.where(fid==j)[0]
        n,mu,sd=fit_value(x,d,t,q,fit,seed,dev)
        if j>=0:
            with torch.no_grad():
                proxy[hold]=n(transform(x[:,hold],mu,sd))[2].cpu().clamp(-4,4)
    save(dict(state=n.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu(),proxy=proxy,seed=seed,device=dev,arms=ARMS),RUN/f'policy_{seed}.pt')
    print('fit',seed,dev,len(t),round(float(proxy.std()),4),round(time.perf_counter()-tm,2),flush=True)
    del x,n
    student.train_students(p,d,t,fuse(q,(proxy/.15).sigmoid()),proxy,seed,dev)
def get_policy(seed,dev):
    rec=load(RUN/f'policy_{seed}.pt')
    assert rec['arms']==ARMS and rec['seed']==seed
    n=Multi(rec['mu'].size(-1))
    n.load_state_dict(rec['state'])
    return n.to(dev).eval(),rec['mu'].to(dev),rec['sd'].to(dev)
if __name__=='__main__':
    import student
    for seed in SEEDS:
        if all((RUN/f'{k}_{seed}.pt').exists() for k in (*student.MODES,'policy')):continue
        safe(lambda dev:train(seed,dev))

