from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'papers' / 'figures_v3'
OUT.mkdir(parents=True, exist_ok=True)
FONT = 'Times New Roman'
plt.rcParams.update({
    'font.family': FONT, 'font.size': 9.5, 'axes.titlesize': 10.5,
    'axes.labelsize': 9.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'axes.edgecolor': '#333333',
    'axes.titlecolor': 'black', 'text.color': 'black',
})
BLUE='#4472C4'; TEAL='#2F75B5'; GREEN='#70AD47'; ORANGE='#ED7D31'; PURPLE='#8064A2'; RED='#C00000'; GRAY='#000000'; LIGHT='#F2F2F2'
SPLITS=['new','blind','external','rescaled']


def save(fig, name):
    fig.savefig(OUT/name, dpi=400, bbox_inches='tight', facecolor='white')
    plt.close(fig)

allv=pd.read_csv(ROOT/'code/pilot/phase19/tta/all_scores.csv')
ab=pd.read_csv(ROOT/'code/pilot/phase19/tta/ablate.csv')
sensor=pd.read_csv(ROOT/'code/pilot/phase19/sensor/all_scores.csv')
coupling=pd.read_csv(ROOT/'code/pilot/phase19/coupling/all_scores.csv')
factor=pd.read_csv(ROOT/'code/pilot/phase19/factor/all_scores.csv')
lattice=pd.read_csv(ROOT/'code/pilot/phase19/lattice/all_scores.csv')

# 15. Seed-wise paired effects, directly from all_scores.csv.
fig, axs = plt.subplots(1,3, figsize=(14,4.6), facecolor='white')
for ax,metric,label in zip(axs,['ap50','ap75','map5095'],['AP50','AP75','AP50:95']):
    for panel, split in enumerate(['external','rescaled']):
        pass
    # Use two x positions for each split, with seed lines within each split.
    xbase=np.array([0,1,3,4],float)
    colors=[ORANGE, PURPLE]
    for j,split in enumerate(['external','rescaled']):
        d=allv[allv['split']==split]
        piv=d[d['mode'].isin(['baseline','mean'])].groupby(['seed','mode'])[metric].mean().unstack()
        for seed,row in piv.iterrows():
            if 'baseline' not in row or 'mean' not in row: continue
            ax.plot([xbase[2*j],xbase[2*j+1]],[row['baseline'],row['mean']],color=colors[j],alpha=.55,lw=1.0,marker='o',ms=3)
        ax.scatter([xbase[2*j]]*len(piv),piv['baseline'],s=16,color=colors[j],alpha=.7,label=f'{split} centre' if j==0 else f'{split} centre')
        ax.scatter([xbase[2*j+1]]*len(piv),piv['mean'],s=16,color=colors[j],alpha=.95,marker='D',label=f'{split} 25-view')
        ax.text((xbase[2*j]+xbase[2*j+1])/2,0.03,'Δ',transform=ax.get_xaxis_transform(),ha='center',color=colors[j],weight='bold')
    ax.set_xticks(xbase,['centre','25-view','centre','25-view']); ax.set_ylabel(label); ax.set_title(label,weight='bold',color='black'); ax.grid(axis='y',alpha=.22)
    ax.axvline(2.0,color='#BBBBBB',lw=.8)
    if metric=='ap50': ax.legend(frameon=False,fontsize=8,ncol=2,loc='lower left')
fig.suptitle('Seed-wise paired effect of reference-conditioned calibration',fontsize=14,weight='bold',color='black')
fig.text(.5,.01,'Each line averages VV and VH within one seed. Orange: external, purple: rescaled.',ha='center',fontsize=9,color=GRAY)
save(fig,'exp_seed_stability_v3.png')

# 16. Distribution and paired changes by metric over the ten seed-polarization pairs.
fig, axs = plt.subplots(1,3, figsize=(14,4.5), facecolor='white')
for ax,metric,label in zip(axs,['ap50','ap75','map5095'],['AP50','AP75','AP50:95']):
    rows=[]
    for split in ['external','rescaled']:
        for mode in ['baseline','mean']:
            q=allv[(allv['split']==split)&(allv['mode']==mode)][['seed','pol',metric]].copy(); q['condition']=f'{split}\n{mode}'; rows.append(q)
    dd=pd.concat(rows,ignore_index=True)
    order=['external\nbaseline','external\nmean','rescaled\nbaseline','rescaled\nmean']
    palette=[ORANGE,'#F4B183',PURPLE,'#B4A7D6']
    vals=[dd.loc[dd['condition']==name,metric].to_numpy() for name in order]
    bp=ax.boxplot(vals,positions=np.arange(4),widths=.5,patch_artist=True,showfliers=False,medianprops={'color':'#222222','linewidth':1.0})
    for patch,color in zip(bp['boxes'],palette): patch.set_facecolor(color); patch.set_edgecolor('#555555'); patch.set_linewidth(.8)
    rng=np.random.default_rng(3407)
    for i,v in enumerate(vals): ax.scatter(i+rng.uniform(-.13,.13,size=len(v)),v,s=10,color='#303030',alpha=.65,zorder=3)
    ax.set_xticks(range(4),order)
    ax.set_xlabel(''); ax.set_ylabel(label); ax.set_title(label,weight='bold',color='black'); ax.grid(axis='y',alpha=.2)
fig.suptitle('Distribution across ten seed-polarization pairs',fontsize=14,weight='bold',color='black')
fig.text(.5,.01,'Boxes show the interquartile range. Points are the completed VV/VH evaluations.',ha='center',fontsize=9,color=GRAY)
save(fig,'exp_pair_distribution_v3.png')

# 17. Sensor and precision path matrix. All values are means over seeds and polarizations.
mode_order=['postgrid','pregrid','balanced','nobin','postgrid_ratio','pregrid_ratio','balanced_ratio','nobin_ratio']
labels=['post-grid','pre-grid','balanced','nobin','post-grid\nratio','pre-grid\nratio','balanced\nratio','nobin\nratio']
mat=np.array([[sensor[(sensor['mode']==m)&(sensor['split']==sp)].map5095.mean() for sp in SPLITS] for m in mode_order])
fig,ax=plt.subplots(figsize=(8.5,5.4),facecolor='white'); im=ax.imshow(mat,cmap='Blues',aspect='auto'); ax.set_xticks(range(4),SPLITS); ax.set_yticks(range(len(labels)),labels); ax.set_xlabel('Evaluation partition'); ax.set_title('Sensor and precision-path intervention matrix',fontsize=13,weight='bold',color='black')
for i in range(mat.shape[0]):
  for j in range(mat.shape[1]): ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if mat[i,j]>40 else '#17365D')
cb=fig.colorbar(im,ax=ax,shrink=.86); cb.set_label('AP50:95')
fig.text(.5,.01,'Values are means over the five seeds and two polarizations. Ratio rows retain the recorded ratio-path intervention.',ha='center',fontsize=8.5,color=GRAY)
save(fig,'exp_sensor_matrix_v3.png')

# 18. Mechanism cross-check matrix. Canonical non-ratio controls only, with the raw variant in a separate row.
sets=[('Factor',factor,['factor','align','mixed','permuted']),('Coupling',coupling,['clean5','main_effects','interaction','joint','unpaired']),('Lattice',lattice,['jensen','curvature','variance','scrambled','wrongside'])]
fig,axs=plt.subplots(1,3,figsize=(15,5.7),facecolor='white')
for ax,(title,df,modes) in zip(axs,sets):
  mat=np.array([[df[(df['mode']==m)&(df['split']==sp)].map5095.mean() for sp in SPLITS] for m in modes])
  im=ax.imshow(mat,cmap='YlGnBu',aspect='auto'); ax.set_title(title,weight='bold',color='black'); ax.set_xticks(range(4),SPLITS,rotation=25); ax.set_yticks(range(len(modes)),modes); ax.set_xlabel('split')
  for i in range(mat.shape[0]):
   for j in range(mat.shape[1]): ax.text(j,i,f'{mat[i,j]:.1f}',ha='center',va='center',fontsize=7.8,color='white' if mat[i,j]>40 else '#17365D')
fig.suptitle('Mechanism cross-checks under fixed candidates',fontsize=14,weight='bold',color='black')
fig.text(.5,.01,'Each panel uses the recorded intervention family and reports AP50:95 averaged over seeds and polarizations.',ha='center',fontsize=9,color=GRAY)
save(fig,'exp_mechanism_matrix_v3.png')

# 19. External/rescaled AP50:95 deltas for intervention families.
base=allv[allv['mode']=='baseline'].groupby('split').map5095.mean()
families=[('sensor',sensor,['postgrid','pregrid','balanced','nobin']),('factor',factor,['factor','align','mixed','permuted']),('coupling',coupling,['clean5','main_effects','interaction','joint','unpaired']),('lattice',lattice,['jensen','curvature','variance','scrambled','wrongside'])]
fig,axs=plt.subplots(1,2,figsize=(14,5.0),facecolor='white')
for ax,sp in zip(axs,['external','rescaled']):
 rows=[]; names=[]
 for fam,df,modes in families:
   for m in modes:
    val=df[df['mode']==m].groupby('split').map5095.mean().get(sp,np.nan)-base.get(sp,np.nan)
    rows.append(val); names.append(f'{fam}:{m}')
 order=np.argsort(rows); rows=np.array(rows)[order]; names=np.array(names)[order]
 colors=[BLUE if 'sensor' in n else GREEN if 'factor' in n else ORANGE if 'coupling' in n else PURPLE for n in names]
 ax.barh(np.arange(len(rows)),rows,color=colors); ax.axvline(0,color='black',lw=.8); ax.set_yticks(np.arange(len(rows)),names,fontsize=7.5); ax.set_xlabel('Δ AP50:95 vs centre baseline'); ax.set_title(sp,weight='bold',color='black'); ax.grid(axis='x',alpha=.2)
 for y,v in enumerate(rows): ax.text(v+(0.04 if v>=0 else -0.04),y,f'{v:+.2f}',va='center',ha='left' if v>=0 else 'right',fontsize=7)
fig.suptitle('Cross-protocol localization changes on DSSDD conditions',fontsize=14,weight='bold',color='black')
fig.text(.5,.01,'Rows use only completed intervention summaries. Positive values indicate higher AP50:95 than the centre-view baseline.',ha='center',fontsize=9,color=GRAY)
save(fig,'exp_cross_protocol_delta_v3.png')

# 20. View-count marginal response and cost, based on completed ablation table.
fig,axs=plt.subplots(1,2,figsize=(13,4.6),facecolor='white')
for split,col in [('external',ORANGE),('rescaled',PURPLE)]:
 q=ab[ab['split']==split].groupby('views').map5095.mean().sort_index(); axs[0].plot(q.index,q.values,'o-',color=col,lw=2,label=split); axs[1].plot(q.index,(q.values-q.iloc[0])/(q.index-q.index[0]+1e-9), 'o-', color=col,lw=2,label=split)
axs[0].set_xlabel('Views per proposal'); axs[0].set_ylabel('AP50:95'); axs[0].set_xticks([1,3,9,25]); axs[0].set_title('Accuracy response',weight='bold',color='black'); axs[0].grid(alpha=.2); axs[0].legend(frameon=False)
axs[1].set_xlabel('Views per proposal'); axs[1].set_ylabel('Gain per additional view'); axs[1].set_xticks([1,3,9,25]); axs[1].set_title('Marginal gain per evaluation',weight='bold',color='black'); axs[1].grid(alpha=.2)
fig.suptitle('View-count efficiency on external proposal conditions',fontsize=14,weight='bold',color='black')
save(fig,'exp_view_efficiency_v3.png')

print('generated', 6, 'new experimental figures')
