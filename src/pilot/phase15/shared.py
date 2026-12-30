"""Shared models, data and resource limits. No server dependencies."""
import os,sys,json,subprocess,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
BASE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('SAR_PROJECT_ROOT', str(BASE.parents[2])))
PRE=BASE.parent/'phase13'
RUN=BASE/'runs'
RUN.mkdir(exist_ok=True)
sys.path[:0]=[str(PRE),str(BASE.parent)]
from experiment import Head,lossfn,to_frame,absolute
import metrics
SEEDS=(3407,42,123,2026,827)
FOLDS=[('ab15','c7e0'),('e9f8','3e73','2c24'),('3e64','5cd4','ef1c')]
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=True

def choice():
    if os.getenv('SAR_CPU')=='1':return 'cpu'
    try:
        raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True,timeout=5)
        other=[s for s in raw.splitlines() if s.split(',')[0].strip()!=str(os.getpid()) and any(x in s.lower() for x in ['python','llama','ollama','cuda','blender','pytorch'])]
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=5).splitlines()[0])
        if not other and free>=1800 and torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(float(os.environ.get('SAR_FRACTION','.28')))
            return 'cuda'
    except Exception: pass
    return 'cpu'
def check(dev):
    if dev=='cuda' and choice()!='cuda':raise InterruptedError()
def safe(fn):
    try:return fn(choice())
    except (torch.cuda.OutOfMemoryError,InterruptedError):
        print('Using CPU after resource check',flush=True)
    if torch.cuda.is_initialized():torch.cuda.empty_cache()
    return fn('cpu')
def save(obj,path):
    tmp=path.with_suffix('.partial')
    torch.save(obj,tmp)
    tmp.replace(path)
def load(path):
    return torch.load(path,weights_only=True,map_location='cpu')
def read(sp,seed):
    path=BASE/'external_cache'/f'external_{seed}.pt' if sp=='external' else PRE/'cache'/f'{sp}_{seed}.pt'
    if path.is_file():return load(path)
    if sp=='external':
        import prepare_inputs as prep
        with np.load(BASE/'external_cache/compact.npz') as z:
            amp=torch.from_numpy(z['img']).repeat_interleave(2,2).repeat_interleave(2,3)
            img=torch.cat([amp,torch.ones_like(amp[:,:1])],1)
            data={}
            for pol in ('vv','vh'):
                full=z[f'{seed}_{pol}']
                mask=full[:,:,4]>=.05
                idx=torch.from_numpy(np.where(mask)[0]).long()
                d=torch.from_numpy(full[mask])
                p=torch.cat([prep.render(img,ix,b) for ix,b in zip(idx.split(96),d.split(96))])
                assert hashlib.sha256(p.numpy().tobytes()).hexdigest()==str(z[f'h{seed}_{pol}'])
                data[pol]=dict(p=p,d=d,full=torch.from_numpy(full),idx=idx)
            return data
    import prepare_inputs as prep
    prep.ROOT=ROOT
    img,ids=prep.load_im(sp)
    data={}
    with np.load(ROOT/'profiles8'/f's{seed}.npz') as z:
        for pol in ('vv','vh'):
            key=f'{sp}_{pol}'
            full=z[key+'_d']; fit=sp in ('cal','holdout','fresh')
            idx=torch.from_numpy(ids[f'i{seed}_{pol}']).long()
            if not fit:assert np.array_equal(idx.numpy(),np.where(full[:,:,4]>=.05)[0])
            d=torch.from_numpy(full if fit else full[full[:,:,4]>=.05])
            assert len(d)==len(idx)
            p=torch.cat([prep.render(img,ix,b) for ix,b in zip(idx.split(96),d.split(96))])
            item=dict(p=p,d=d,full=torch.from_numpy(full),idx=idx)
            if fit:item['t']=torch.from_numpy(z[key+'_t'])
            data[pol]=item
    return data
def rows(sp):
    return json.loads((BASE/'external_cache/external.json' if sp=='external' else ROOT/'profiles8'/f'{sp}.json').read_text(encoding='utf-8-sig'))
def train_data(seed):
    out=[];fold=[];keys=set()
    groups={v:j for j,ss in enumerate(FOLDS) for v in ss}
    for sp in ('cal','holdout','fresh'):
        rr=rows(sp)
        keys.update(r['key'] for r in rr)
        for pol,v in read(sp,seed).items():
            assert pol in ('vv','vh')
            fold+= [groups[rr[i]['scene']] for i in v['idx'].tolist()]
            out.append([v[n] for n in ('p','d','t')])
    for sp in ('new','blind'):
        assert not keys.intersection(r['key'] for r in rows(sp))
        assert not set(groups).intersection(r['scene'] for r in rows(sp))
    return [torch.cat(x) for x in zip(*out)]+[torch.tensor(fold)]
def masks():
    a=torch.ones(4,32,32,1,dtype=torch.float16)
    a[0,8:24,:8]=0
    a[1,:8,8:24]=0
    a[2,8:24,24:]=0
    a[3,24:,8:24]=0
    assert ((a==0).sum((1,2,3))==128).all() and (a.prod(0)[8:24,8:24]==1).all()
    return a
@torch.inference_mode()
def paired(net,p,d,dev):
    m=masks().to(dev)
    out=[]
    for x,b in zip(p.split(96),d.split(96)):
        x=x.to(dev);b=b.to(dev)
        views=torch.cat([x[None],x[None]*m[:,None]],0).flatten(0,1)
        b=b.repeat(5,1)
        pred=absolute(net(views,b),b).clamp(0,64).view(5,-1,4)
        visible=pred[0]
        hidden=pred[1:].permute(1,0,2).diagonal(dim1=1,dim2=2)
        out.append(torch.stack([visible,hidden],1).cpu())
    r=torch.cat(out)
    assert r.shape==(len(p),2,4) and r.isfinite().all()
    return r
def model(path):
    n=Head()
    n.load_state_dict(load(path)['state'])
    return n.eval()

