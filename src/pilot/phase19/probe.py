"""Score calibration x proposal controls in memory without modifying the upstream detector."""
from counterfactual import *
from reference import data
import score19
from benchmark import free_gpu
SP=('new','blind','external','rescaled')
keys=['seed','mode','split','pol','rounded','ap50','ap75','map5095','invalid','n','switched','device']
@torch.inference_mode()
def predict(seed,sample,dev):
    p,d,full,ref=sample
    d=d.to(dev)
    a,b,mask=views(p,d,seed,dev)
    x=torch.where(mask[:,None,None,None],b,a)
    out={}
    for arm in ARMS:
        n=loadnet(arm,seed,dev)
        for key,z in [(arm,x),(arm+'_ratio',b)]:
            out[key]=torch.cat([n(xx,dd) for xx,dd in zip(z.split(256),d.split(256))]).cpu().numpy()
    return out,int(mask.sum())
def main(folder='factor'):
    root=HERE/folder
    root.mkdir(exist_ok=True)
    results=[]
    if torch.cuda.is_available():torch.cuda.set_per_process_memory_fraction(.20)
    for seed in reversed(SEEDS):
        if not all(fname(k,seed).is_file() for k in ARMS):
            print('pending',seed,flush=True)
            continue
        for sp in SP:
            dest=root/f'part_{sp}_{seed}.csv'
            if dest.exists():
                with dest.open() as fin:
                    saved=list(csv.DictReader(fin))
                for r in saved:
                    for k in ('seed','rounded','invalid','n','switched'):r[k]=int(r[k])
                    for k in score19.AP:r[k]=float(r[k])
                results+=saved
                continue
            labels=rows('external' if sp=='rescaled' else sp)
            gt=[np.asarray(r['boxes'],np.float64).reshape(-1,4) for r in labels]
            record=[]
            for pol,sample in data(seed,sp):
                full=sample[2].numpy();mask=full[:,:,4]>=.05
                assert np.array_equal(full[mask],sample[1].numpy())
                dev='cpu'
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    free,util=free_gpu()
                    if free>4600:dev='cuda'
                try:out,count=predict(seed,sample,dev)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    dev='cpu'
                    out,count=predict(seed,sample,dev)
                for k,v in out.items():
                    boxes,bad=scores.replace_boxes(full,mask,v,False)
                    ap=scores.score([z[z[:,4]>0] for z in boxes],gt)
                    record.append(dict(seed=seed,split=sp,pol=pol,mode=k,rounded=0,invalid=bad,
                                       n=len(v),switched=count,device=dev,**ap))
            score19.export(dest,keys,record)
            results+=record
            print('done',seed,sp,dev,flush=True)
    if not results:return
    per,avg=score19.summarize(results)
    for k,rs in [('all_scores',results),('per_seed',per),('averages',avg)]:
        score19.export(root/(k+'.csv'),list(rs[0]),rs)
    print(len(results),'records',flush=True)
if __name__=='__main__':main()
