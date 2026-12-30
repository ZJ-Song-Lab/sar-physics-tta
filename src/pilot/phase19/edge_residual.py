"""Zero-initialized four-side state residual for ship-box localization."""
import os,time,csv
import numpy as np
import torch
from torch import nn
from common import *
from reference import data,scene,represent,anchor
from radiometry import inputs
import scores

OUT=HERE/'edge';OUT.mkdir(exist_ok=True)

def scene_base(sample,seed,dev):
    p,d,full,ref=sample;d=d.to(dev);ref=ref.to(dev);x,b,v=inputs(p,d,dev)
    amp=x.expm1();bg=b.expm1();g,_,fall=scene(ref,d);anc=anchor(seed,dev)
    return represent(amp,bg,v,g,anc),d,fall

class EdgeResidual(nn.Module):
    def __init__(self,seed,dev):
        super().__init__();self.base=additional.AxialCNN();self.base.load_state_dict(load(fname('nobin',seed))['state']);self.base.to(dev).eval()
        for p in self.base.parameters():p.requires_grad_(False)
        self.proj=nn.Sequential(nn.Conv1d(8,16,1),nn.SiLU())
        self.scan=nn.GRU(16,16,batch_first=True,bidirectional=True)
        self.delta=nn.Sequential(nn.Linear(4*32+6,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,4)).to(dev)
        self.proj.to(dev);self.scan.to(dev)
        nn.init.zeros_(self.delta[-1].weight);nn.init.zeros_(self.delta[-1].bias)
    def side_features(self,x):
        # The sequence runs along the four proposal sides.  Thickness is four
        # pixels and the two directions share parameters.
        a=x.float().permute(0,3,1,2)
        seq=[a[:,:,:,0:4].mean(3),a[:,:,:,28:32].mean(3),
             a[:,:,0:4,:].mean(2),a[:,:,28:32,:].mean(2)]
        q=[]
        for z in seq:
            h=self.proj(z).transpose(1,2);_,hn=self.scan(h);q.append(hn.transpose(0,1).flatten(1))
        return torch.cat(q,1)
    def forward(self,x,d):
        with torch.no_grad():pred,_=self.base.relative(x,d)
        wh=(d[:,2:4]-d[:,:2]).clamp_min(1e-5).log(); geom=torch.stack((wh,wh.flip(1),2*d[:,4:5].expand_as(wh)-1),2).flatten(1)
        delta=.08*self.delta(torch.cat((self.side_features(x),geom),1)).tanh().view(-1,2,2)
        return pred+delta

def train_one(seed,dev):
    path=OUT/f'edge_residual_{seed}.pt'
    if path.exists():return
    _,sample=next(data(seed,'fit'));p,d,t,ref=sample;base,d,fall=scene_base((p,d,None,ref),seed,dev);t=t.to(dev);target=to_frame(t,d).reshape(-1,2,2).transpose(1,2)
    net=EdgeResidual(seed,dev);opt=torch.optim.AdamW(list(net.proj.parameters())+list(net.scan.parameters())+list(net.delta.parameters()),lr=.002,weight_decay=.001);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,.0002);hist=[];t0=time.perf_counter()
    for ep,batches in enumerate(orders(seed,len(d),dev)):
        acc=0.
        for ix in batches:
            pred=net(base[ix],d[ix]);loss=lossfn(pred,target[ix]);opt.zero_grad(set_to_none=True);(64*loss).backward();torch._foreach_mul_([w.grad for w in net.parameters() if w.grad is not None],1/64);nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step();acc+=float(loss.detach())*len(ix)
        sch.step();hist.append(acc/len(d));
        if ep%6==5:print('seed',seed,'epoch',ep+1,'loss',hist[-1],flush=True)
    save(dict(state={'proj':net.proj.cpu().state_dict(),'scan':net.scan.cpu().state_dict(),'delta':net.delta.cpu().state_dict()},mode='edge_residual',seed=seed,loss=hist,seconds=time.perf_counter()-t0),path);print('saved',path,flush=True)

@torch.inference_mode()
def evaluate_one(seed,dev):
    net=EdgeResidual(seed,dev);rec=load(OUT/f'edge_residual_{seed}.pt')['state'];net.proj.load_state_dict(rec['proj']);net.scan.load_state_dict(rec['scan']);net.delta.load_state_dict(rec['delta']);net.eval();rows_out=[]
    for sp in ('new','blind','external','rescaled'):
        labels=rows('external' if sp=='rescaled' else sp);gt=[np.asarray(r['boxes'],float).reshape(-1,4) for r in labels]
        for pol,sample in data(seed,sp):
            full=sample[2].numpy();keep=full[:,:,4]>=.05;base,d,fall=scene_base(sample,seed,dev);q=torch.cat([net(base[i:i+256],d[i:i+256]) for i in range(0,len(d),256)]);boxes=absolute(q,d).clamp(0,64).cpu().numpy();pred,bad=scores.replace_boxes(full,keep,boxes,False);ap=scores.score([z[z[:,4]>0] for z in pred],gt);rows_out.append(dict(seed=seed,split=sp,pol=pol,mode='edge_residual',invalid=bad,**ap));print(seed,sp,pol,flush=True)
    path=OUT/'scores.csv';exists=path.exists();
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows_out[0]));
        if not exists:w.writeheader()
        w.writerows(rows_out)

if __name__=='__main__':
    seed=int(os.environ.get('EDGE_SEED','3407'));dev=os.environ.get('EDGE_DEVICE','cuda');train_one(seed,dev);evaluate_one(seed,dev)
