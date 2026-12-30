"""Local checksum import and independent CPU rescore of every AP entry. No GPU use."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import csv,hashlib,json,sys,shutil
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scores import metrics
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BK=ROOT/'SAR_server_backup'
SERVER=BK/'4-dinghuibianyua'
SEEDS=[3407,42,123,2026,827]
GROUPS=['main','nested','transfer','radiometry','exposure','rescaled']
def folder(g):return HERE if g=='main' else HERE/g
def dst(g):return HERE/'runs' if g=='main' else HERE/g
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ingest(groups):
    tag='initial'
    files=json.loads((BK/(tag+'_manifest.json')).read_text())['files']
    ct=0
    for g in groups:
        sub='phase15/'+dst(g).name+'/'
        for rel,(n,h,t) in files.items():
            if not rel.startswith(sub) or not rel.endswith(('.pt','.npz')):continue
            store=SERVER/rel
            assert store.is_file() and sha(store)==h,store
            want=HERE.parent/rel
            want.parent.mkdir(exist_ok=True,parents=True)
            if not want.exists():shutil.copyfile(store,want)
            assert sha(want)==h,want
            ct+=1
    print('import verified',ct,flush=True)
def rescore(job):
    g,sp,seed,pol=job
    if sp=='external':
        archive=HERE/'external_cache'/('rescaled.npz' if g=='rescaled' else 'compact.npz')
        key=f'{seed}_{pol}'
        labels=HERE/'external_cache/external.json'
    else:
        archive=ROOT/'profiles8'/f's{seed}.npz'
        key=f'{sp}_{pol}_d';labels=ROOT/'profiles8'/f'{sp}.json'
    gt=[np.asarray(r['boxes'],np.float64).reshape(-1,4) for r in json.loads(labels.read_text(encoding='utf-8-sig'))]
    with np.load(archive) as z:full=z[key]
    i,j=np.nonzero(full[...,4]>=.05)
    rows=list(csv.DictReader((folder(g)/f'scores_{sp}.csv').open()))
    tests={(v['mode'],int(v['rounded'])):v for v in rows if int(v['seed'])==seed and v['pol']==pol}
    worst=0;count=0
    with np.load(dst(g)/f'pred_{seed}_{sp}_{pol}.npz') as z:
        assert len(tests)==2*(len(z.files)+1)
        for k in ['raw',*z.files]:
            q=full[i,j,:4] if k=='raw' else z[k]
            assert q.shape==(len(i),4) and np.isfinite(q).all()
            for rnd in (0,1):
                xy=np.round(q*8)/8 if rnd else q
                ok=((xy[:,0]<xy[:,2])&(xy[:,1]<xy[:,3])&(xy.min(1)>=0)&(xy.max(1)<=64))
                candidate=full.copy()
                candidate[i[ok],j[ok],:4]=xy[ok]
                assert np.array_equal(full[...,4],candidate[...,4])
                vals=metrics.score([a[a[:,4]>0] for a in candidate],gt)
                err=max(abs(100*vals[m]-float(tests[k,rnd][m])) for m in ('ap50','ap75','map5095'))
                assert err<1e-6,(job,k,rnd,err)
                worst=max(worst,err);count+=1
    return count,worst
if __name__=='__main__':
    groups=sys.argv[1:] or GROUPS
    ingest(groups)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for g in groups:
            splits=['external'] if g=='rescaled' else ['new','blind','external']
            jobs=[(g,sp,s,pol) for sp in splits for s in SEEDS for pol in ('vv','vh')]
            data=list(pool.map(rescore,jobs))
            result=dict(group=g,archives=len(data),rows=sum(t[0] for t in data),max_abs_error=max(t[1] for t in data))
            print(result,flush=True)
            (folder(g)/'local_check.json').write_text(json.dumps(result,indent=2))

