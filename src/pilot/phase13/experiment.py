"""Train paired crops. All coordinates are in detector units (8 source pixels)."""
import os,sys,time,subprocess,json,csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from prepare_inputs import CACHE,HERE,ROOT,SEEDS
sys.path.insert(0,str(HERE.parent))
import metrics
OUT=HERE/'runs'
OUT.mkdir(exist_ok=True)
MODES=['direct','jitter','all_edges','crossed','opposite']
def device():
    # Never signal other processes. Use CPU if another compute worker owns the GPU.
    if os.environ.get('SAR_CPU')=='1':return 'cpu'
    try:
        raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
        other=[s for s in raw.splitlines() if s.split(',')[0].strip()!=str(os.getpid()) and any(x in s.lower() for x in ['python','llama','ollama','cuda','blender'])]
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        if other or free<1700:return 'cpu'
        return 'cuda'
    except Exception:return 'cpu'
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a,b,s=1):
            return nn.Sequential(nn.Conv2d(a,b,3,stride=s,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU())
        self.trunk=nn.Sequential(block(8,16),block(16,24,2),block(24,32),block(32,32,2))
        self.readout=nn.Sequential(nn.Linear(2*8*32+3,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,2))
    def forward(self,p,d):
        with torch.autocast(device_type='cuda',dtype=torch.float16,cache_enabled=False,enabled=p.is_cuda):
            h=self.trunk((p if p.is_cuda else p.float()).permute(0,3,1,2))
        h=h.float()
        x=torch.stack([h.mean(2),h.mean(3)],1).flatten(2)
        w=(d[:,2:4]-d[:,:2]).clamp_min(1e-5).log()
        g=torch.stack([w,w.flip(1),2*d[:,4:5].expand_as(w)-1],2)
        z=torch.cat([x,x.flip(1),g],-1)
        a=self.readout(z)
        c=.5+.45*a[...,0].tanh()
        r=.5*(.4*a[...,1]).clamp(-1.75,1.5).exp()
        return torch.stack([c-r,c+r],2)
def area(x): return x[:,0]*x[:,1]
def lossfn(p,y):
    i=area((torch.minimum(p[:,:,1],y[:,:,1])-torch.maximum(p[:,:,0],y[:,:,0])).clamp_min(0))
    a=area(p[:,:,1]-p[:,:,0])+area(y[:,:,1]-y[:,:,0])
    return 1-(i/(a-i).clamp_min(1e-6)).mean()+F.smooth_l1_loss(p,y,beta=.05)

def data(seed):
    rows=[row for split in ('cal','holdout','fresh') for row in torch.load(CACHE/f'{split}_{seed}.pt',weights_only=True).values()]
    return [torch.cat([v[k] for v in rows]) for k in ('p','d','t','jp','j','side')]
def to_frame(box,ref):
    scale=(ref[:,2:4]-ref[:,:2]).repeat(1,2)
    return (box-ref[:,:2].repeat(1,2))/scale
def absolute(y,d):
    return d[:,:2].repeat(1,2)+y.transpose(1,2).flatten(1)*(d[:,2:4]-d[:,:2]).repeat(1,2)
def fit(tr,mode,seed,dev):
    torch.manual_seed(seed+9911)
    torch.set_num_threads(3)
    n=Head().to(device=dev,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(n.parameters(),lr=.002,weight_decay=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,18,.00015)
    hist=[]
    p,d,t,jp,j,side=tr
    # Same forward count within all paired training arms. Direct is a clean baseline.
    for ep in range(18):
        if dev=='cuda' and device()!='cuda':
            raise InterruptedError('Yielding this run to other GPU work')
        n.train()
        acc=torch.zeros((),device=dev)
        for ix in torch.randperm(len(d)).split(128):
            a,b,g,c,e,k=[x[ix].to(dev) for x in tr]
            count=len(ix)
            if mode=='direct':c,e=a,b
            box=torch.cat((b,e))
            y=n(torch.cat((a,c)),box)
            lab=to_frame(g.repeat(2,1),box).view(-1,2,2).transpose(1,2)
            loss=lossfn(y,lab)
            if mode not in ('direct','jitter'):
                clean,shifted=absolute(y,box).chunk(2)
                error=F.smooth_l1_loss(to_frame(shifted,b),to_frame(clean.detach(),b),beta=.04,reduction='none')
                sign=b.new_tensor([1,1,-1,-1])
                # Only use the training box to identify whether the displaced side crossed the true boundary.
                crossed=(((g-b[:,:4])*sign>=0)&((g-e[:,:4])*sign<0)).gather(1,k[:,None]).float()
                if mode=='all_edges':
                    aux=error.mean()
                else:
                    which=(k+2)%4 if mode=='opposite' else k
                    aux=(error.gather(1,which[:,None])*crossed).sum()/crossed.sum().clamp_min(1)
                loss=loss+.6*aux
            opt.zero_grad(set_to_none=True)
            (loss*64).backward()
            for w in n.parameters():w.grad.mul_(1/64)
            nn.utils.clip_grad_norm_(n.parameters(),3.)
            opt.step()
            acc+=loss.detach()*count
        schedule.step()
        hist.append(float(acc)/len(d))
    assert np.isfinite(hist).all()
    return n.eval(),hist
@torch.no_grad()
def assess(net,seed,mode,dev):
    rows=[]
    for sp in ('new','blind'):
        gt=[np.array(r['boxes'],np.float32).reshape(-1,4) for r in json.loads((ROOT/'profiles8'/f'{sp}.json').read_text())]
        for pol,item in torch.load(CACHE/f'{sp}_{seed}.pt',weights_only=True).items():
            q=[]
            for a,b in zip(item['p'].split(256),item['d'].split(256)):
                b=b.to(dev)
                q.append(absolute(net(a.to(dev),b),b).clamp(0,64).cpu())
            q=torch.cat(q)
            assert q.isfinite().all()
            np.savez_compressed(OUT/f'{mode}_{seed}_{sp}_{pol}.npz',boxes=q.numpy())
            for rnd in (0,1):
                pred=item['full'].numpy().copy()
                use=pred[:,:,4]>=.05
                coords=(q*8).round()/8 if rnd else q
                good=(coords[:,2:]>coords[:,:2]).all(1)
                pred[use,:4]=torch.where(good[:,None],coords,item['d'][:,:4]).numpy()
                assert np.array_equal(pred[:,:,4],item['full'][:,:,4].numpy())
                s=metrics.score([x[x[:,4]>0] for x in pred],gt)
                rows.append(dict(seed=seed,mode=mode,split=sp,pol=pol,rounded=rnd,**{k:100*s[k] for k in ['ap50','ap75','map5095']}))
    return rows
def one(tr,seed,mode,dev):
    if dev=='cuda':torch.cuda.set_per_process_memory_fraction(.30)
    start=time.perf_counter()
    n,hist=fit(tr,mode,seed,dev)
    result=assess(n,seed,mode,dev)
    record=dict(history=hist,mode=mode,seed=seed,device=dev,sec=time.perf_counter()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20 if dev=='cuda' else 0,metrics=result)
    torch.save(n.cpu().state_dict(),OUT/f'{mode}_{seed}.pt')
    (OUT/f'{mode}_{seed}.json').write_text(json.dumps(record,indent=1))
    print(seed,mode,dev,round(record['sec'],1),round(record['peak_MiB']),[round(np.mean([r['ap75'] for r in result if r['split']==s and r['rounded']==0]),2) for s in ('new','blind')],flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    for seed in SEEDS:
        tr=data(seed)
        for mode in MODES:
            if (OUT/f'{mode}_{seed}.json').is_file(): continue
            retry=False
            try:one(tr,seed,mode,device())
            except (torch.cuda.OutOfMemoryError,InterruptedError):retry=True
            if torch.cuda.is_initialized():torch.cuda.empty_cache()
            if retry:one(tr,seed,mode,'cpu')
        del tr

