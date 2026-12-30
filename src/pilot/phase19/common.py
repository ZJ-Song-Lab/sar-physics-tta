"""Shared protocol and inference-only utilities for experiments 19 and 20."""
from pathlib import Path
import sys,os,time,csv,json,hashlib
HERE=Path(__file__).resolve().parent
P15=HERE.parent/'phase15'
sys.path.insert(0,str(P15))
from shared import *
import additional, radiometry, scores
from additional import AxialCNN,BATCH,EPOCHS
from radiometry import inputs
OUT=HERE/'runs'
OUT.mkdir(exist_ok=True)
TRAIN=('cal','holdout','fresh')
TEST=('new','blind','external')
def encode(x,b,v):
    delta=(x-b[:,None,None]).clamp(-3,5)
    u=((delta-.12)/2).clamp(0,1)
    return (torch.cat([x-4.5,delta,u.amin(-1,keepdim=True),u.amax(-1,keepdim=True),u],-1)*v).half()
def newnet(dev):
    return AxialCNN().to(dev,memory_format=torch.channels_last)
def initopt(net,dev):
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=dev=='cuda')
    return opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,.00015)
def step(net,opt,loss):
    opt.zero_grad(set_to_none=True)
    (64*loss).backward()
    torch._foreach_mul_([w.grad for w in net.parameters() if w.grad is not None],1/64)
    torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
    opt.step()
def fname(mode,seed):return OUT/f'{mode}_{seed}.pt'
def write_net(net,mode,seed,dev,hist,seconds):
    assert np.isfinite(hist).all()
    save(dict(state=net.cpu().state_dict(),mode=mode,seed=seed,loss=hist,device=dev,seconds=seconds),fname(mode,seed))
    print(mode,seed,dev,round(seconds,2),hist[-1],flush=True)
def orders(seed,n,dev):
    gen=torch.Generator().manual_seed(seed+8271)
    return [torch.randperm(n,generator=gen).to(dev).split(BATCH) for _ in range(EPOCHS)]
def loadnet(mode,seed,dev):
    n=newnet(dev);n.load_state_dict(load(fname(mode,seed))['state'])
    return n.eval()
def start():
    print('device',choice(),torch.__version__,flush=True)
    print('clock',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)

