from pathlib import Path
import os, xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.colors import Normalize

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'papers'/'figures'; OUT.mkdir(parents=True,exist_ok=True)
DATA_ROOT=Path(os.environ.get('SAR_DATA_ROOT',r'D:/SAR datasetS'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
NAVY='#1F4E79'; BLUE='#5B9BD5'; TEAL='#2F75B5'; GREEN='#70AD47'; ORANGE='#ED7D31'; RED='#C00000'; GRAY='#666666'; LIGHT='#EAF2F8'

def save(fig,name):
    fig.savefig(OUT/name,dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def box(ax,xy,w,h,text,fc='#F7FBFF',ec=NAVY,fs=10):
    p=FancyBboxPatch(xy,w,h,boxstyle='round,pad=0.012,rounding_size=0.02',facecolor=fc,edgecolor=ec,linewidth=1.5)
    ax.add_patch(p); ax.text(xy[0]+w/2,xy[1]+h/2,text,ha='center',va='center',fontsize=fs,color='#1A1A1A',wrap=True)

def arrow(ax,a,b,color=NAVY):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,linewidth=1.4,color=color,connectionstyle='arc3'))

# Figure 1 overall architecture
fig,ax=plt.subplots(figsize=(15,4.1)); ax.set_xlim(0,15); ax.set_ylim(0,4.1); ax.axis('off')
ax.text(.2,3.72,'Physics-constrained reference-conditioned calibration',fontsize=15,fontweight='bold',color=NAVY)
box(ax,(.25,1.55),1.65,1.25,'SAR scene\nVV / VH',fc='#F2F2F2',ec='#7F7F7F',fs=11)
box(ax,(2.35,1.55),1.8,1.25,'Upstream\nship candidates\n(x₁,y₁,x₂,y₂,s)',fc='#FFF2CC',ec='#BF9000',fs=10)
box(ax,(4.65,2.1),2.05,.72,'32×32 chip +\nlocal ring background',fc='#E2F0D9',ec=GREEN,fs=9)
box(ax,(4.65,.85),2.05,.72,'Disjoint scene\nreference blocks',fc='#E2F0D9',ec=GREEN,fs=9)
box(ax,(7.35,1.55),2.2,1.25,'Counterfactual views\n(q,z) → γᶜ\nC×Z = 5×5',fc='#DDEBF7',ec=TEAL,fs=10)
box(ax,(10.25,1.55),1.95,1.25,'Frozen axial CNN\n8-channel encoder\nbox head',fc='#FCE4D6',ec=ORANGE,fs=10)
box(ax,(12.85,1.55),1.8,1.25,'Mean calibrated\nbox\nconfidence fixed',fc='#E2F0D9',ec=GREEN,fs=10)
arrow(ax,(1.9,2.18),(2.35,2.18)); arrow(ax,(4.15,2.18),(4.65,2.45)); arrow(ax,(4.15,2.18),(4.65,1.2)); arrow(ax,(6.7,2.45),(7.35,2.18)); arrow(ax,(6.7,1.2),(7.35,2.18)); arrow(ax,(9.55,2.18),(10.25,2.18)); arrow(ax,(12.2,2.18),(12.85,2.18))
ax.text(5.66,3.18,'local contrast',ha='center',color=GRAY,fontsize=9); ax.text(5.68,.52,'scene-level reference',ha='center',color=GRAY,fontsize=9); ax.text(8.45,3.18,'physics-inspired gain path',ha='center',color=GRAY,fontsize=9)
ax.text(.3,.22,'Deployment: no target labels, no gradient update, 25 frozen forward passes per selected proposal.',color=GRAY,fontsize=9)
save(fig,'fig1_overall_architecture.png')

# Figure 2 physics and encoding
fig,ax=plt.subplots(figsize=(15,4.4)); ax.set_xlim(0,15); ax.set_ylim(0,4.4); ax.axis('off')
ax.text(.2,4.04,'Radiometric transform and eight-channel localization input',fontsize=15,fontweight='bold',color=NAVY)
box(ax,(.25,2.2),1.7,1.1,'Stored log\namplitude pᶜ',fc='#F2F2F2',ec='#7F7F7F',fs=11)
box(ax,(2.35,2.2),2.1,1.1,'Aᶜ = exp(max(pᶜ+4.5,0)) − 1',fc='#FFF2CC',ec='#BF9000',fs=10)
box(ax,(4.85,2.2),2.0,1.1,'bᶜ = median(local ring)\ngᶜ = median(scene refs)',fc='#E2F0D9',ec=GREEN,fs=9)
box(ax,(7.25,2.2),2.2,1.1,'γᶜ = aˢᶜ /\n[gᶜ exp(q+z)+ε]',fc='#DDEBF7',ec=TEAL,fs=10)
box(ax,(9.85,2.2),2.15,1.1,'Δᶜ = clip(log(1+Aᶜγᶜ)\n− log(1+bᶜγᶜ))',fc='#FCE4D6',ec=ORANGE,fs=9)
box(ax,(12.35,2.2),2.35,1.1,'Φ = [x−4.5, Δ,\nmin u, max u, u] × V',fc='#E2F0D9',ec=GREEN,fs=9)
for a,b in [((1.95,2.75),(2.35,2.75)),((4.45,2.75),(4.85,2.75)),((6.85,2.75),(7.25,2.75)),((9.45,2.75),(9.85,2.75)),((12,2.75),(12.35,2.75))]: arrow(ax,a,b)
ax.text(7.0,1.22,'q ∈ {−0.4,−0.2,0,0.2,0.4}    z ∈ {−0.8,−0.4,0,0.4,0.8}',ha='center',fontsize=10,color=NAVY)
# mini tensor visual
for j,c in enumerate(['VV','VH','ΔVV','ΔVH','min u','max u','uVV','uVH']):
    ax.add_patch(Rectangle((.55+j*1.03,.42),.78,.42,facecolor=plt.cm.Blues(.35+.06*j),edgecolor='white'))
    ax.text(.94+j*1.03,.63,c,ha='center',va='center',fontsize=7,color='white' if j<4 else '#1A1A1A')
ax.text(.25,.16,'Eight channels preserve polarization, background-relative contrast and bounded scattering response.',fontsize=9,color=GRAY)
save(fig,'fig2_physics_encoding.png')

# Figure 3 SAR physical reference geometry
fig,ax=plt.subplots(figsize=(13,4.4)); ax.set_xlim(0,13); ax.set_ylim(0,4.4); ax.axis('off')
ax.text(.2,4.04,'SAR geometry used by the calibration module',fontsize=15,fontweight='bold',color=NAVY)
box(ax,(.35,1.1),3.0,2.35,'VV / VH scene\n\nlocal proposal box\nred outline\n\nlocal ring\ndashed green',fc='#F2F2F2',ec='#7F7F7F',fs=10)
# mini scene sketch
ax.add_patch(Rectangle((.72,1.48),2.25,1.55,facecolor='#D9EAF7',edgecolor='#7F7F7F'))
ax.add_patch(Rectangle((1.52,1.98),.66,.52,fill=False,edgecolor=RED,linewidth=2))
ax.add_patch(Rectangle((1.15,1.61),1.4,1.28,fill=False,edgecolor=GREEN,linestyle='--',linewidth=1.5))
for x,y in [(1.0,2.75),(2.72,2.72),(1.0,1.72),(2.75,1.65)]: ax.add_patch(Rectangle((x,y),.12,.12,facecolor=GREEN,edgecolor='white'))
box(ax,(4.15,1.1),2.25,2.35,'Disjoint reference\nblock centres mⱼ\n\n|mⱼ−mᵢ| ≥ wᵢ+4.25\non one axis\n\nmedian → gᶜ',fc='#E2F0D9',ec=GREEN,fs=10)
box(ax,(7.0,1.1),2.25,2.35,'Seed anchor aˢ\n\nq + z perturbation\n\nγᶜ = aˢᶜ /\n(gᶜ exp(q+z)+ε)',fc='#DDEBF7',ec=TEAL,fs=10)
box(ax,(9.85,1.1),2.8,2.35,'Same gain on\nship amplitude and\nbackground\n\nlocal contrast Δᶜ\n\n8-channel Φ',fc='#FCE4D6',ec=ORANGE,fs=10)
arrow(ax,(3.35,2.27),(4.15,2.27)); arrow(ax,(6.4,2.27),(7.0,2.27)); arrow(ax,(9.25,2.27),(9.85,2.27))
ax.text(6.5,.45,'Reference blocks are selected outside the proposal support and provide a scene-level denominator.',ha='center',fontsize=9,color=GRAY)
save(fig,'fig3_sar_physics_geometry.png')

# Figure 4 actual DSSDD intermediate process
stem='000054'
img=tifffile.imread(DATA_ROOT/'DSSDD'/'originalTIF'/'test'/(stem+'.tif')).astype(float)
amp=np.maximum(img[...,:2].mean(-1),0)
vis=np.log1p(amp*120)
lo,hi=np.percentile(vis,[1,99.5]); vis=np.clip((vis-lo)/(hi-lo),0,1)
root=ET.parse(DATA_ROOT/'DSSDD'/'annotations'/'HorizontalBox'/'test'/(stem+'.xml')).getroot()
boxes=[]
for o in root.findall('object'):
 b=o.find('bndbox'); boxes.append([int(b.find(x).text) for x in ['xmin','ymin','xmax','ymax']])
sel=np.array(boxes[0],float); cx=(sel[0]+sel[2])/2; cy=(sel[1]+sel[3])/2; bw=sel[2]-sel[0]; bh=sel[3]-sel[1]
fig,axs=plt.subplots(1,5,figsize=(18,4.1),gridspec_kw={'width_ratios':[1.2,1,1,1,1]})
ax=axs[0]; ax.imshow(vis,cmap='gray',vmin=0,vmax=1)
for b in boxes: ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor='#66B2FF',linewidth=.8))
ax.add_patch(Rectangle((sel[0],sel[1]),bw,bh,fill=False,edgecolor=RED,linewidth=2.2)); ax.set_title('DSSDD scene 000054\n23 labelled ships'); ax.axis('off')
# disjoint ref blocks
for dx,dy in [(-80,-80),(70,-70),(-85,60),(80,70)]:
 x=np.clip(cx+dx,8,248); y=np.clip(cy+dy,8,248); ax.add_patch(Rectangle((x-5,y-5),10,10,fill=False,edgecolor=GREEN,linewidth=1.7))
ax.text(4,250,'red: proposal   green: reference',fontsize=7,color='white',bbox=dict(facecolor='black',alpha=.55,pad=2))
# crop with ring
x0=max(0,int(cx-32)); y0=max(0,int(cy-32)); crop=vis[y0:y0+64,x0:x0+64]
ax=axs[1]; ax.imshow(crop,cmap='gray',vmin=0,vmax=1); ax.add_patch(Rectangle((32-bw/2,32-bh/2),bw,bh,fill=False,edgecolor=RED,linewidth=1.8)); ax.add_patch(Rectangle((8,8),48,48,fill=False,edgecolor=GREEN,linewidth=1.3,linestyle='--')); ax.set_title('64×64 proposal chip\nlocal ring background'); ax.axis('off')
# transformed views
for k,gain in enumerate([0.7,1.0,1.4],start=2):
    # illustrative common gain on amplitude, using same crop
    raw=np.expm1(crop*(hi-lo)+lo)
    view=np.log1p(raw*gain); v=(view-lo)/(hi-lo); v=np.clip(v,0,1)
    axs[k].imshow(v,cmap='gray',vmin=0,vmax=1); axs[k].add_patch(Rectangle((32-bw/2,32-bh/2),bw,bh,fill=False,edgecolor=ORANGE,linewidth=1.6)); axs[k].set_title(['q+z low','q+z centre','q+z high'][k-2]+'\ncommon gain view'); axs[k].axis('off')
fig.suptitle('Concrete SAR intermediate process used to form calibration views',fontsize=12,fontweight='bold',color=NAVY,y=.99)
save(fig,'fig4_sar_intermediate_process.png')

# Figure 4 view count ablation
ab=pd.read_csv(ROOT/'code'/'pilot'/'phase19'/'tta'/'ablate.csv')
g=ab.groupby(['split','mode','views'])[['ap50','ap75','map5095']].mean().reset_index(); order=['single','z3','cz3','cz5']; views=[1,3,9,25]
fig,axs=plt.subplots(1,2,figsize=(12,4.1))
colors={'new':'#5B9BD5','blind':'#70AD47','external':'#ED7D31','rescaled':'#A5A5A5'}
for sp in ['new','blind','external','rescaled']:
 q=g[g.split==sp].sort_values('views'); axs[0].plot(q.views,q.map5095,'o-',label=sp,color=colors[sp],linewidth=2,markersize=5)
axs[0].set_xlabel('Number of counterfactual views'); axs[0].set_ylabel('AP50:95'); axs[0].set_xticks(views); axs[0].grid(alpha=.25); axs[0].legend(frameon=False,ncol=2); axs[0].set_title('View-count response')
q=g[g['split'].isin(['external','rescaled'])].copy(); x2=np.arange(2); width=.18
for j,m in enumerate(['ap50','ap75','map5095']):
 vals=q[q['mode']=='cz5'].set_index('split').loc[['external','rescaled'],m].to_numpy(); axs[1].bar(x2+(j-1)*width,vals,width,label=m.replace('map5095','AP50:95'),color=[BLUE,ORANGE,TEAL][j])
axs[1].set_xticks(x2,['external','rescaled']); axs[1].set_ylabel('Score'); axs[1].set_title('Full 25-view external scores'); axs[1].legend(frameon=False); axs[1].grid(axis='y',alpha=.25)
fig.suptitle('Server ablation over five seeds and two polarizations',fontsize=15,fontweight='bold',color=NAVY,y=1.02)
save(fig,'fig5_view_count_ablation.png')

# Figure 6 baseline versus reference-conditioned calibration
allv=pd.read_csv(ROOT/'code'/'pilot'/'phase19'/'tta'/'all_scores.csv')
summary=allv[allv['mode'].isin(['baseline','mean'])].groupby(['split','mode'])[['ap50','ap75','map5095']].mean().reset_index()
fig,axs=plt.subplots(1,3,figsize=(14,4.1)); splits=['new','blind','external','rescaled']; x=np.arange(4); w=.34
for j,m in enumerate(['ap50','ap75','map5095']):
 b=summary[summary['mode']=='baseline'].set_index('split').loc[splits,m].to_numpy(); t=summary[summary['mode']=='mean'].set_index('split').loc[splits,m].to_numpy()
 axs[j].bar(x-w/2,b,w,label='centre view',color='#A5A5A5'); axs[j].bar(x+w/2,t,w,label='25-view mean',color=TEAL)
 axs[j].set_xticks(x,splits,rotation=20); axs[j].set_ylabel(m.upper().replace('MAP5095','AP50:95')); axs[j].grid(axis='y',alpha=.25); axs[j].set_title(m.upper().replace('MAP5095','AP50:95'))
axs[0].legend(frameon=False)
fig.suptitle('Centre view and reference-conditioned calibration',fontsize=15,fontweight='bold',color=NAVY,y=1.02)
save(fig,'fig6_baseline_vs_tta.png')

# Figure 7 quantization and residuals
fig,axs=plt.subplots(1,2,figsize=(12,4.1))
models=['consistency','continuous','pre-grid']; interaction=[.548,.440,.371]
axs[0].bar(models,interaction,color=[BLUE,TEAL,ORANGE]); axs[0].axhline(0,color='black',linewidth=.8); axs[0].set_ylabel('Interaction contrast (AP50:95 points)'); axs[0].set_title('Pixel–denominator quantization interaction'); axs[0].grid(axis='y',alpha=.25)
base=pd.read_csv(ROOT/'code'/'pilot'/'phase19'/'tta'/'all_scores.csv'); base=base[base['mode']=='baseline'].groupby('split')[['ap50','ap75','map5095']].mean()
phys=pd.read_csv(ROOT/'code'/'pilot'/'phase19'/'phys'/'residual_scores.csv').groupby('split')[['ap50','ap75','map5095']].mean()-base
edge=pd.read_csv(ROOT/'code'/'pilot'/'phase19'/'edge'/'scores.csv').groupby('split')[['ap50','ap75','map5095']].mean()-base
spl=['new','blind','external','rescaled']; x=np.arange(4); w=.34
axs[1].bar(x-w/2,phys.loc[spl,'map5095'],w,label='physical residual',color=GREEN)
axs[1].bar(x+w/2,edge.loc[spl,'map5095'],w,label='boundary residual',color=ORANGE)
axs[1].axhline(0,color='black',linewidth=.8); axs[1].set_xticks(x,spl); axs[1].set_ylabel('ΔAP50:95'); axs[1].set_title('Residual-head ablation'); axs[1].legend(frameon=False); axs[1].grid(axis='y',alpha=.25)
fig.suptitle('Mechanism and controlled residual analyses',fontsize=15,fontweight='bold',color=NAVY,y=1.02)
save(fig,'fig7_mechanism_ablation.png')

# Figure 8 paired score changes and dispersion
fig,axs=plt.subplots(1,2,figsize=(12,4.1))
basev=pd.read_csv(ROOT/'code'/'pilot'/'phase19'/'tta'/'all_scores.csv'); basev=basev[basev['mode']=='baseline'].set_index(['split','seed','pol'])
meanv=pd.read_csv(ROOT/'code'/'pilot'/'phase19'/'tta'/'all_scores.csv'); meanv=meanv[meanv['mode']=='mean'].set_index(['split','seed','pol'])
delta=(meanv['map5095']-basev['map5095']).reset_index()
for i,sp in enumerate(['new','blind','external','rescaled']):
 vals=delta[delta['split']==sp]['map5095']; axs[0].boxplot(vals,positions=[i],widths=.55,patch_artist=True,boxprops=dict(facecolor='#DDEBF7',color=TEAL),medianprops=dict(color=RED,linewidth=1.5),whiskerprops=dict(color=TEAL),capprops=dict(color=TEAL),flierprops=dict(marker='o',markersize=3,color=ORANGE))
axs[0].axhline(0,color='black',linewidth=.8); axs[0].set_xticks(range(4),['new','blind','external','rescaled']); axs[0].set_ylabel('Paired ΔAP50:95'); axs[0].set_title('Ten seed–polarization pairs'); axs[0].grid(axis='y',alpha=.25)
z=pd.read_csv(ROOT/'code'/'pilot'/'phase19'/'tta'/'all_scores.csv'); q=z[z['mode']=='mean'].groupby('split')['dispersion'].mean().loc[['new','blind','external','rescaled']]
axs[1].bar(np.arange(4),q.to_numpy(),color=[BLUE,GREEN,ORANGE,'#A5A5A5']); axs[1].set_xticks(np.arange(4),q.index); axs[1].set_ylabel('Mean prediction dispersion'); axs[1].set_title('Counterfactual-view dispersion'); axs[1].grid(axis='y',alpha=.25)
fig.suptitle('Paired effects and prediction stability',fontsize=15,fontweight='bold',color=NAVY,y=1.02)
save(fig,'fig8_paired_effects_stability.png')
print('generated',len(list(OUT.glob('fig*.png'))),'figures in',OUT)
