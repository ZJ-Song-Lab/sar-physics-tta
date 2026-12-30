"""Four-cell analysis for the same candidates. Q = quantized, F = floating, numerator first."""
from statistics19 import *
def table():
    r=read('swap.csv')
    rd={(x['split'],x['mode'],x['pair'],int(x['seed']),x['pol']):np.array([float(x[k]) for k in ap]) for x in r}
    assert len(rd)==len(r) and not any(int(x['invalid']) for x in r)
    cross=read('precision_cross.csv')
    tol=[]
    for x in cross:
        if int(x['step']) not in (0,24):continue
        key=(x['split'],x['mode'],'QQ' if x['step']=='24' else 'FF',int(x['seed']),x['pol'])
        if key in rd:tol.append(np.abs(rd[key]-[float(x[k]) for k in ap]))
    print(len(r),'swap rows',len(tol),'replayed corners','max delta',np.max(tol))
    out=[];data=[]
    for sp in splits[2:]:
        for m in ('ideal','nobin','pregrid'):
            ss=[s for s in seeds if all((sp,m,k,s,p) in rd for k in ('QQ','QF','FQ','FF') for p in ('vv','vh'))]
            if not ss:continue
            q={k:np.stack([.5*(rd[sp,m,k,s,'vv']+rd[sp,m,k,s,'vh']) for s in ss]) for k in ('QQ','QF','FQ','FF')}
            ef={'num_given_F':q['QF']-q['FF'],'den_given_F':q['FQ']-q['FF'],
                'joint':q['QQ']-q['FF'],'interaction':q['QQ']-q['QF']-q['FQ']+q['FF'],
                'num_given_Q':q['QQ']-q['FQ'],'den_given_Q':q['QQ']-q['QF']}
            print(sp,m,len(ss),' '.join(f'{a}={b[:,2].mean():.3f}' for a,b in {**q,'interaction':ef['interaction']}.items()))
            if len(ss)<5:continue
            for k,z in {**q,**ef}.items():
                for i,name in enumerate(ap):
                    out.append(dict(split=sp,mode=m,contrast=k,metric=name,mean=z[:,i].mean(),
                                    sd=z[:,i].std(ddof=1),positive=int((z[:,i]>0).sum()),**{'s'+str(s):a for s,a in zip(ss,z[:,i])}))
    save('swap_effects.csv',out)
if __name__=='__main__':table()
