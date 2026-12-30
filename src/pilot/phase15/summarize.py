"""Produce descriptive paired comparisons, preserving detector and image grouping."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
GROUPS=['main','nested','transfer','radiometry','exposure','rescaled']
SPLITS=['new','blind','external']
KEYS=['ap50','ap75','map5095']
PAIRS={
'main':[('gain','full'),('gain','clean'),('gain','geom'),('gain','permuted'),('gain','gate'),('gain','jitter'),('aux_gain','aux_direct'),('aux_gain','aux_shuffle'),('stu_gain_kd','stu_box_kd')],
'nested':[('stu_gain_kd','stu_box_kd'),('stu_gain_kd','stu_direct'),('stu_gain_kd','stu_shuffle_kd')],
'transfer':[('joint','null'),('joint','rank_ring'),('rank_all','raw'),('joint_gain','joint_shuffle')],
'radiometry':[('ratio','raw'),('ratio','source'),('ratio','offset'),('ratio','rank'),('switch_ratio','source')],
'exposure':[('frozen','raw'),('frozen','frozen_orig'),('experts','raw'),('dual','clean2'),('consistent','raw'),('consistent','frozen'),('consistent','dual'),('consistent','experts')],
'rescaled':[('consistent','raw'),('consistent','frozen'),('consistent','dual'),('consistent','experts'),('frozen','raw'),('ratio','raw')]}
def folder(g):return BASE if g=='main' else BASE/g
def splits(g):return ['external'] if g=='rescaled' else SPLITS
def read_all():
    scored=[];comp=[];scene_pairs=[];checks={}
    for g in GROUPS:
        for sp in splits(g):
            df=pd.read_csv(folder(g)/f'scores_{sp}.csv',keep_default_na=False)
            assert set(df['seed'])=={42,123,827,2026,3407} and set(df.pol)=={'vv','vh'}
            assert df.groupby('mode').size().eq(20).all() and set(df.rounded)=={0,1}
            assert not df.duplicated(['seed','pol','rounded','mode']).any()
            assert df.split.eq(sp).all() and np.isfinite(df[KEYS]).all().all()
            df.insert(0,'run',g)
            scored.append(df)
            scene=pd.read_csv(folder(g)/f'scenes_{sp}.csv',keep_default_na=False)
            means=scene[scene.scene!='DSSDD_unknown'].groupby(['mode','scene'])[KEYS].mean()
            seedavg=df[df.rounded==0].groupby(['mode','seed'])[KEYS].mean()
            checks[g,sp]=seedavg
            for a,b in PAIRS[g]:
                diff=seedavg.loc[a]-seedavg.loc[b]
                ds=means.loc[a]-means.loc[b]
                for k in KEYS:
                    comp.append(dict(run=g,split=sp,mode=a,ref=b,metric=k,delta=diff[k].mean(),sd=diff[k].std(),
                        seed_wins=int((diff[k]>1e-8).sum()),groups=len(ds),group_wins=int((ds[k]>1e-8).sum()),**{f'seed_{j}':v for j,v in diff[k].items()}))
                for key,row in ds.iterrows():
                    scene_pairs.append(dict(run=g,split=sp,mode=a,ref=b,scene=key,**row.to_dict()))
    for sp in SPLITS:
        for g in GROUPS[:-1]:np.testing.assert_allclose(checks['main',sp].loc['raw'],checks[g,sp].loc['raw'],atol=1e-9)
        for g,a,h,b in [('main','aux_direct','radiometry','source'),('main','aux_direct','exposure','frozen_orig'),('transfer','rank_all','radiometry','rank'),('main','stu_direct','nested','stu_direct')]:
            np.testing.assert_allclose(checks[g,sp].loc[a],checks[h,sp].loc[b],atol=1e-6)
    tab=pd.concat(scored,ignore_index=True)
    tab.to_csv(BASE/'all_scores.csv',index=False)
    avg=tab.groupby(['run','split','mode','rounded'])[KEYS].mean()
    avg.to_csv(BASE/'averages.csv')
    pd.DataFrame(comp).to_csv(BASE/'paired_effects.csv',index=False)
    pd.DataFrame(scene_pairs).to_csv(BASE/'scene_deltas.csv',index=False)
    gpu=[]
    for run in ('additional','transfer','radiometry','exposure'):
        d=pd.read_csv(BASE/f'gpu_{run}.csv')
        gpu.append(dict(run=run,n=len(d),mean=d.utilization.mean(),median=d.utilization.median(),peak=d.utilization.max(),temp_peak=d.temp_C.max()))
    pd.DataFrame(gpu).to_csv(BASE/'gpu_summary.csv',index=False)
    switches=[]
    for g in ['radiometry','exposure','rescaled']:
        items=[line.split() for line in (BASE/f'{g}.log').read_text().splitlines() if line.startswith('switch ')]
        for sp,q in pd.DataFrame(items).groupby(2):
            assert len(q)==10
            n=q[4].astype(int).sum();k=q[5].astype(int).sum()
            switches.append(dict(run=g,split=sp,n=n,triggered=k,rate=k/n))
    pd.DataFrame(switches).to_csv(BASE/'switches.csv',index=False)
    print('rows',len(tab),'comparisons',len(comp),'scene contrasts',len(scene_pairs))
if __name__=='__main__':read_all()
