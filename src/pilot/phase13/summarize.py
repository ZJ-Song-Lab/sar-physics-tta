from pathlib import Path
import csv,json,numpy as np
base=Path(__file__).resolve().parent
out=base/'runs'
seeds=[3407,42,123,2026,827]
modes=['direct','jitter','all_edges','crossed','opposite']
def save(n,r):
    with (base/n).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
records=[json.loads((out/f'{m}_{s}.json').read_text()) for m in modes for s in seeds]
print('devices',set(r['device'] for r in records),'peak allocator',max(r['peak_MiB'] for r in records))
assert all(len(r['history'])==18 and np.isfinite(r['history']).all() for r in records)
rows=sum([r['metrics'] for r in records],[])
assert len(rows)==200
save('all.csv',rows)
agg=[];pairs=[]
for s in ('new','blind'):
    for rnd in (0,1):
        a={}
        for m in modes:
            sub=[r for r in rows if (r['mode'],r['split'],r['rounded'])==(m,s,rnd)]
            assert [(r['seed'],r['pol']) for r in sub]==[(v,p) for v in seeds for p in ('vv','vh')]
            b=np.array([[r[k] for k in ('ap50','ap75','map5095')] for r in sub]).reshape(5,2,3)
            a[m]=b.mean(1)
            avg=a[m].mean(0)
            print(s,rnd,m,avg.round(3))
            agg.append(dict(split=s,round=rnd,mode=m,ap50=avg[0],ap75=avg[1],map5095=avg[2],sd75=a[m][:,1].std(ddof=1),vv75=b[:,0,1].mean(),vh75=b[:,1,1].mean()))
        for method in ['jitter','all_edges','crossed']:
            for control in modes:
                if method==control:continue
                d=a[method]-a[control]
                pairs.append(dict(split=s,round=rnd,mode=method,control=control,d50=d[:,0].mean(),d75=d[:,1].mean(),dmap=d[:,2].mean(),wins=int((d[:,1]>0).sum()),**dict(zip(['s'+str(v) for v in seeds],d[:,1]))))
                if method=='crossed' and not rnd: print('crossed minus',control,d[:,1].round(3))
save('summary.csv',agg);save('paired.csv',pairs)

