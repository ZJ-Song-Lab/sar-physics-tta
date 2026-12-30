"""Exploratory challenge with the old Phase 5 rescaled proposals, DSSDD only."""
from exposure import *
import prepare_inputs as prep
import scores
ALT=BASE/'rescaled'
ALT.mkdir(exist_ok=True)
@torch.inference_mode()
def main(dev):
    with np.load(BASE/'external_cache/compact.npz') as z:
        amp=torch.from_numpy(z['img']).repeat_interleave(2,2).repeat_interleave(2,3)
        img=torch.cat([amp,torch.ones_like(amp[:,:1])],1)
    with np.load(BASE/'external_cache/rescaled.npz') as z:
        for seed in SEEDS:
            check(dev)
            refs={m:OUT/f'{m}_{seed}.pt' for m in MODES}
            refs.update(frozen=RUN/f'aux_{seed}_aux_direct.pt',ratio=path(seed,'ratio'))
            nets={}
            for k,p in refs.items():
                n=AxialCNN();n.load_state_dict(load(p)['state'])
                nets[k]=n.eval().to(dev,memory_format=torch.channels_last)
            for pol in ('vv','vh'):
                dest=ALT/f'pred_{seed}_external_{pol}.npz'
                if dest.is_file():continue
                full=z[f'{seed}_{pol}']
                keep=full[:,:,4]>=.05
                idx=torch.from_numpy(np.where(keep)[0]).long()
                b=torch.from_numpy(full[keep])
                p=torch.cat([prep.render(img,ix,r) for ix,r in zip(idx.split(96),b.split(96))])
                d=b.to(dev)
                raw,correct,flag=views(p,d,seed,dev)
                def evaluate(k,x):
                    return torch.cat([nets[k](a,r) for a,r in zip(x.split(256),d.split(256))])
                out={k:evaluate(k,torch.where(flag[:,None,None,None],correct,raw)) for k in (*MODES,'frozen')}
                out['frozen_orig']=evaluate('frozen',raw)
                out['ratio']=evaluate('ratio',correct)
                out['experts']=torch.where(flag[:,None],out['ratio'],out['frozen_orig'])
                assert all(y.isfinite().all() for y in out.values())
                tmp=dest.with_suffix('.tmp')
                with tmp.open('wb') as f:np.savez_compressed(f,**{k:v.cpu().numpy() for k,v in out.items()})
                tmp.replace(dest)
                print('switch',seed,'rescaled',pol,len(d),int(flag.sum()),dev,flush=True)
def score():
    scores.BASE=ALT
    results=[]
    with np.load(BASE/'external_cache/rescaled.npz') as z:
        for seed in SEEDS:
            for pol in ('vv','vh'):
                full=z[f'{seed}_{pol}']
                results.append(scores.evaluate(seed,'external',pol,full,rows('external'),ALT/f'pred_{seed}_external_{pol}.npz'))
    scores.write_tables('external',results)
if __name__=='__main__':
    if '--score-only' not in sys.argv:safe(main)
    score()

