"""Data integrity and paired comparisons. AP points, continuous boxes only."""
from pathlib import Path
import csv,collections,itertools,statistics,json
import numpy as np
here=Path(__file__).resolve().parent
seeds=(3407,42,123,2026,827)
splits=('new','blind','external','rescaled')
ap=('ap50','ap75','map5095')
def read(file):
    with (here/file).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(file,r):
    if not r:return
    with (here/file).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(r[0]));w.writeheader();w.writerows(r)
def getrows(file):
    rr=read(file)
    d=collections.defaultdict(dict)
    for r in rr:
        if r.get('rounded','0')!='0':continue
        key=(r['split'],r['mode'],int(r['seed']))
        assert r['pol'] not in d[key]
        d[key][r['pol']]=[float(r[k]) for k in ap]
    out={}
    for (sp,k,s),rr in d.items():
        assert set(rr)=={'vv','vh'}
        out.setdefault((sp,k),{})[s]=np.mean(list(rr.values()),axis=0)
    return {k:np.stack([rs[s] for s in seeds]) for k,rs in out.items()}
def paired(a,b,new,old,sp):
    out=[]
    for i,m in enumerate(ap):
        z=a[:,i]-b[:,i]
        out.append(dict(split=sp,metric=m,method=new,control=old,mean=a[:,i].mean(),
                        baseline=b[:,i].mean(),delta=z.mean(),paired_sd=z.std(ddof=1),wins=int((z>0).sum()),
                        **{'s'+str(s):v for s,v in zip(seeds,z)}))
    return out
def main():
    rows=getrows('all_scores.csv')
    assert len(rows)==64
    pairs=[('regret','uniform'),('regret','rotated'),('regret','scene'),('scene','ratio'),('uniform','scene'),
           ('scene','independent'),('mixed','factor'),('mixed','align'),('teach','codes'),('codes','ideal'),
           ('pregrid','postgrid'),('pregrid','nobin'),('balanced','nobin'),('nobin','ideal'),('nobin','source')]
    for folder in ('factor','codes','sensor'):rows.update(getrows(folder+'/all_scores.csv'))
    for sp in splits:
        assert np.max(np.abs(rows[sp,'ideal']-rows[sp,'consistent']))<.01
    if (here/'strict/all_scores.csv').exists():
        strict=getrows('strict/all_scores.csv')
        assert len(strict)==192
        deviations=[abs(z-rows[k]).max() for k,z in strict.items() if k in rows]
        print('strict vs cached max absolute deviation',max(deviations))
        rows.update(strict)
        pairs.extend([('postgrid','postfloat'),('nobin','postfloat'),('postbalanced','postfloat'),
                      ('prejitter','postjitter'),('prejitter','pregrid'),('postjitter','postgrid'),
                      ('nobin_raw','nobin'),('nobin_ratio','nobin')])
        for f in ['pregrid','postgrid','nobin','postfloat']:
            pairs.extend([(f+'_raw',f),(f+'_ratio',f)] if f!='nobin' else [])
    if (here/'lattice/all_scores.csv').exists():
        lattice=getrows('lattice/all_scores.csv')
        assert len(lattice)==72
        assert max(abs(rows[k]-v).max() for k,v in lattice.items() if k in rows)<.05
        rows.update(lattice)
        pairs.extend([('jensen',k) for k in ('nobin','variance','curvature','wrongside','scrambled')])
    result=[];details=[]
    for sp in splits:
        for a,b in pairs:
            result.extend(paired(rows[sp,a],rows[sp,b],a,b,sp))
        if (sp,'postfloat') in rows:
            result.extend(paired(rows[sp,'pregrid']-rows[sp,'nobin'],rows[sp,'postgrid']-rows[sp,'postfloat'],
                                 'pregrid-minus-nobin','postgrid-minus-postfloat',sp))
    for (sp,m),z in sorted(rows.items()):
        details.append(dict(split=sp,mode=m,**dict(zip(ap,z.mean(0))),**{k+'_sd':v for k,v in zip(ap,z.std(0,ddof=1))}))
    save('comparisons.csv',result);save('continuous.csv',details)
    diag=read('mechanism.csv')
    assert len(diag)==40 and sum(int(x['fallback']) for x in diag)==0
    print('total selected',sum(int(x['selected']) for x in diag))
    gpu=[]
    for file in sorted(here.glob('gpu_*.csv')):
        lines=read(file.name)
        if not lines:continue
        a=np.array([[float(r[k]) for k in ('utilization','memory_MiB','temp_C')] for r in lines])
        gpu.append(dict(job=file.stem[4:],samples=len(a),median_pct=np.median(a[:,0]),p90_pct=np.quantile(a[:,0],.9),
                   peak_pct=max(a[:,0]),peak_C=max(a[:,2]),peak_card_mib=max(a[:,1])))
    save('device.csv',gpu)
    controls=read('precision_cross.csv')
    d={}
    for r in controls:
        key=(r['split'],r['mode'],int(r['step']),int(r['seed']),r['pol'])
        assert key not in d
        d[key]=np.array([float(r[k]) for k in ap])
    print('precision records',len(controls))
    xx=[];pv={}
    for sp,m,step in itertools.product(splits[2:],('ideal','pregrid','nobin','postgrid','balanced'),(24,0,12,48,96)):
        try:y=np.stack([(d[sp,m,step,s,'vv']+d[sp,m,step,s,'vh'])/2 for s in seeds])
        except KeyError:continue
        pv[sp,m,step]=y
        xx.extend(paired(y,pv[sp,m,24],f'{m}_{step}',f'{m}_24',sp))
    for sp in splits[2:]:
        if (sp,'nobin',0) not in pv:continue
        for m in ['pregrid','balanced','postgrid']:
            if (sp,m,0) in pv:
                xx.extend(paired(pv[sp,m,24]-pv[sp,m,0],pv[sp,'nobin',24]-pv[sp,'nobin',0],
                    m+'_24-minus-float','nobin_24-minus-float',sp))
    save('precision_contrasts.csv',xx)
    print(len(details),'means',len(result),'paired rows',len(xx),'crossed effects')
if __name__=='__main__':main()
