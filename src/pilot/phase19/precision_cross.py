"""Test-time digital step sweep, with raw TIFFs. No gain gate or model selection."""
from common import *
from archived import _full
from exposure import views
import tifffile,prepare_inputs as prep
from itertools import product
from score19 import export
MODELS=('ideal','nobin','pregrid','postgrid','balanced')
STEPS=(24,0,12,48,96)
def original():
    rr=rows('external')
    files=sorted((Path(os.getenv('SAR_DATA_ROOT',r'D:\SAR datasetS'))/'DSSDD/originalTIF/test').glob('*.tif'))
    assert len(files)==380 and ['DSSDD_'+p.stem for p in files]==[r['key'] for r in rr]
    amp=np.stack([np.sqrt(tifffile.imread(f,maxworkers=1)[:,:,[3,0]].transpose(2,0,1)) for f in files])
    with np.load(BASE/'external_cache/compact.npz') as z:
        assert np.array_equal(np.rint(24*np.log1p(amp)).clip(0,255).astype('u1'),z['img'])
    return torch.from_numpy(24*np.log1p(amp)),[np.array(r['boxes'],dtype=np.float64).reshape(-1,4) for r in rr]
def render(src,ix,d):
    pieces=[]
    for ids,b in zip(ix.split(96),d.split(96)):
        ii,local=ids.unique(return_inverse=True)
        z=src[ii].repeat_interleave(2,2).repeat_interleave(2,3)
        im=torch.cat([z,torch.ones_like(z[:,:1])],1)
        pieces.append(prep.render(im,local,b))
    return torch.cat(pieces)
def models(seed):
    path=HERE.parents[2]/'SAR_server_backup/4-dinghuibianyua/phase19/runs'
    for name in MODELS:
        n=newnet('cpu')
        o=load(path/f'{name}_{seed}.pt')
        assert o['seed']==seed and o['mode']==name
        n.load_state_dict(o['state'])
        yield name,n.eval()
@torch.inference_mode()
def evaluate(p,d,net,seed,dev):
    d=d.to(dev)
    corrected=views(p,d,seed,dev)[1]
    ret={}
    for k,n in net.items():
        n=n.to(dev,memory_format=torch.channels_last)
        ret[k]=torch.cat([n(x,b) for x,b in zip(corrected.split(256),d.split(256))]).cpu().numpy()
    return ret
def main():
    output=HERE/'precision_cross.csv'
    rec=list(csv.DictReader(output.open())) if output.is_file() else []
    done={(int(r['step']),int(r['seed']),r['split'],r['pol'],r['mode']) for r in rec}
    assert len(rec)==len(done)
    fp,gt=original()
    for step in STEPS:
        # Log spacing 1/step, nominal input unit 1/24. Keep the same upper limit.
        src=fp if not step else (fp*(step/24)).round().mul_(24/step).clamp_(0,255)
        for seed in SEEDS:
            net=dict(models(seed))
            for sp,pol in product(('external','rescaled'),('vv','vh')):
                if all((step,seed,sp,pol,k) in done for k in net):continue
                full=_full(seed,sp,pol)
                keep=full[:,:,4]>=.05
                d=torch.from_numpy(full[keep]);ix=torch.from_numpy(np.where(keep)[0]).long()
                p=render(src,ix,d)
                if step==24 and sp=='external':
                    with np.load(BASE/'external_cache/compact.npz') as z:
                        assert hashlib.sha256(p.numpy().tobytes()).hexdigest()==str(z[f'h{seed}_{pol}'])
                dev=choice()
                try:out=evaluate(p,d,net,seed,dev)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    dev='cpu';out=evaluate(p,d,net,seed,dev)
                for k,value in out.items():
                    boxes,bad=scores.replace_boxes(full,keep,value,False)
                    m=scores.score([b[b[:,4]>0] for b in boxes],gt)
                    rec.append(dict(step=step,seed=seed,split=sp,pol=pol,mode=k,device=dev,invalid=bad,**m))
                print('cross',step,seed,sp,pol,dev,len(rec),flush=True)
                export(output,list(rec[0]),rec)
                if dev=='cuda':torch.cuda.empty_cache()
    assert len(rec)==500
if __name__=='__main__':main()
