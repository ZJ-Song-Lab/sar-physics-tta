from __future__ import annotations
from pathlib import Path
import os, xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Ellipse
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'papers' / 'figures_v3'
OUT.mkdir(parents=True, exist_ok=True)
DATA_ROOT = Path(os.environ.get('SAR_DATA_ROOT', r'D:/SAR datasetS'))
FONT = 'Times New Roman'
NAVY='#000000'; BLUE='#4F81BD'; TEAL='#2F75B5'; CYAN='#5B9BD5'; GREEN='#70AD47'; ORANGE='#ED7D31'; RED='#C00000'; PURPLE='#8064A2'; GRAY='#000000'; LIGHT='#F4F7FB'; MINT='#E9F4E4'; PALE='#FFF4D6'; PINK='#FCE4D6'
plt.rcParams.update({'font.family': FONT, 'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12, 'figure.facecolor':'white', 'axes.facecolor':'white', 'savefig.facecolor':'white'})


def save(fig, name):
    fig.savefig(OUT/name, dpi=400, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def rounded(ax, x, y, w, h, text, fc=LIGHT, ec=NAVY, fs=13, lw=1.6, weight='normal'):
    p = FancyBboxPatch((x,y),w,h, boxstyle='round,pad=0.015,rounding_size=0.025', facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(p)
    ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=fs, color='#000000', weight=weight, linespacing=1.15)
    return p


def arrow(ax, a, b, color='#000000', lw=1.5, rad=0.0):
    ax.add_patch(FancyArrowPatch(a,b, arrowstyle='-|>', mutation_scale=14, linewidth=lw, color=color, connectionstyle=f'arc3,rad={rad}'))


def scene_data(stem='000054'):
    tif = DATA_ROOT/'DSSDD'/'originalTIF'/'test'/f'{stem}.tif'
    xml = DATA_ROOT/'DSSDD'/'annotations'/'HorizontalBox'/'test'/f'{stem}.xml'
    img = tifffile.imread(tif).astype(float)
    if img.ndim == 3:
        vv, vh = img[...,0], img[...,1] if img.shape[-1] > 1 else img[...,0]
    else:
        vv = vh = img
    amp = np.maximum((vv + vh)/2, 0)
    vis = np.log1p(amp)
    lo, hi = np.percentile(vis, [1, 99.5]); vis = np.clip((vis-lo)/(hi-lo+1e-9), 0, 1)
    boxes=[]
    root=ET.parse(xml).getroot()
    for obj in root.findall('object'):
        b=obj.find('bndbox')
        if b is not None:
            boxes.append([int(b.find(k).text) for k in ('xmin','ymin','xmax','ymax')])
    return vis, vv, vh, np.asarray(boxes, dtype=float)


def overlay_scene(ax, vis, boxes, selected=0, title=None, ref_centers=None, title_fontsize=14):
    ax.imshow(vis, cmap='gray', vmin=0, vmax=1)
    for k,b in enumerate(boxes):
        col = RED if k == selected else '#69A7D8'
        lw = 2.2 if k == selected else .7
        ax.add_patch(Rectangle((b[0],b[1]), b[2]-b[0], b[3]-b[1], fill=False, edgecolor=col, linewidth=lw))
    if ref_centers:
        for x,y in ref_centers:
            ax.add_patch(Rectangle((x-6,y-6),12,12,fill=False,edgecolor=GREEN,linewidth=1.6))
    if title: ax.set_title(title, fontsize=title_fontsize, weight='bold')
    ax.axis('off')


def chip(vis, box, pad=32):
    cx=(box[0]+box[2])/2; cy=(box[1]+box[3])/2
    x0=max(0,int(cx-pad)); y0=max(0,int(cy-pad)); x1=min(vis.shape[1],x0+2*pad); y1=min(vis.shape[0],y0+2*pad)
    arr=vis[y0:y1,x0:x1]
    return arr, cx-x0, cy-y0

# 1. layered architecture with actual SAR scene
vis,vv,vh,boxes=scene_data('000054'); sel=boxes[0]; cx=(sel[0]+sel[2])/2; cy=(sel[1]+sel[3])/2
refs=[(max(10,min(vis.shape[1]-10,cx-90)),max(10,min(vis.shape[0]-10,cy-80))), (max(10,min(vis.shape[1]-10,cx+85)),max(10,min(vis.shape[0]-10,cy-70))), (max(10,min(vis.shape[1]-10,cx-85)),max(10,min(vis.shape[0]-10,cy+75)))]
fig=plt.figure(figsize=(16,9), facecolor='white'); gs=fig.add_gridspec(3,5,height_ratios=[.34,1.2,1.0], hspace=.32, wspace=.32)
fig.text(.03,.965,'Physics-constrained reference-conditioned calibration',fontsize=20,weight='bold',color='#000000')
fig.text(.03,.935,'A frozen ship-box refiner receives radiometrically coupled counterfactual views built from a disjoint SAR scene reference.',fontsize=14,color=GRAY)
# top stage labels
for i,(lab,col) in enumerate([('OBSERVE','#000000'),('REFERENCE','#000000'),('INTERVENE','#000000'),('REFINE','#000000'),('AGGREGATE','#000000')]):
    fig.text(.06+i*.19,.885,lab,fontsize=14,weight='bold',color=col)
# scene panel
ax=fig.add_subplot(gs[1:,0]); overlay_scene(ax,vis,boxes,0,'A  SAR scene\nVV/VH composite',refs,title_fontsize=16); ax.text(.02,.02,'red: proposal\ngreen: disjoint refs',transform=ax.transAxes,color='white',fontsize=14,bbox=dict(facecolor='black',alpha=.55,pad=3))
# chip panel
ax=fig.add_subplot(gs[1,1]); c,_,_=chip(vis,sel,32); ax.imshow(c,cmap='gray',vmin=0,vmax=1); ax.add_patch(Rectangle((32-(sel[2]-sel[0])/2,32-(sel[3]-sel[1])/2),sel[2]-sel[0],sel[3]-sel[1],fill=False,edgecolor=RED,linewidth=2)); ax.add_patch(Rectangle((8,8),48,48,fill=False,edgecolor=GREEN,linestyle='--',linewidth=1.5)); ax.set_title('B  proposal chip + ring',fontsize=16,weight='bold'); ax.axis('off')
# refs panel
ax=fig.add_subplot(gs[2,1]); overlay_scene(ax,vis,boxes,0,'C  scene reference bank',refs,title_fontsize=16); ax.set_xlim(max(0,cx-150),min(vis.shape[1],cx+150)); ax.set_ylim(min(vis.shape[0],cy+150),max(0,cy-150))
# physical block
ax=fig.add_subplot(gs[1:3,2]); ax.axis('off'); rounded(ax,.05,.72,.9,.18,'local background\nbᶜ = median ring',MINT,GREEN,15); rounded(ax,.05,.47,.9,.18,'scene denominator\ngᶜ = median(rⱼ)',MINT,GREEN,15); rounded(ax,.05,.22,.9,.18,'common gain\nγᶜ = aˢᶜ/[gᶜ exp(q+z)+ε]',PALE,'#BF9000',14); rounded(ax,.05,.04,.9,.13,'same γᶜ on chip + ring',PINK,ORANGE,15,weight='bold'); arrow(ax,(.5,.70),(.5,.66),GREEN); arrow(ax,(.5,.45),(.5,.41),GREEN); arrow(ax,(.5,.20),(.5,.17),ORANGE); ax.text(.5,.93,'D  physical intervention',ha='center',weight='bold',color='#000000',fontsize=16)
# 5x5 lattice
ax=fig.add_subplot(gs[1,3]); ax.set_aspect('equal'); ax.set_xlim(-.5,4.5); ax.set_ylim(-.5,4.5); ax.set_xticks(range(5),['−.4','−.2','0','.2','.4'],fontsize=13); ax.set_yticks(range(5),['−.8','−.4','0','.4','.8'],fontsize=13); ax.set_xlabel('q',labelpad=2,fontsize=13); ax.set_ylabel('z',labelpad=2,fontsize=13); ax.set_title('E  5×5 counterfactual lattice',fontsize=16,weight='bold')
for ix in range(5):
  for iy in range(5):
    val=.25+.75*(1-abs(ix-2)/2)*(.7+.3*(1-abs(iy-2)/2)); ax.add_patch(Rectangle((ix-.45,iy-.45),.9,.9,facecolor=plt.cm.Blues(val),edgecolor='white',lw=1)); ax.text(ix,iy,f'{ix*5+iy+1}',ha='center',va='center',fontsize=12,color='white' if val>.58 else NAVY)
# refiner and output
ax=fig.add_subplot(gs[1,4]); ax.axis('off'); rounded(ax,.06,.62,.88,.25,'Φ = [p, Δ, min, max, u] × V',LIGHT,TEAL,14,weight='bold'); rounded(ax,.06,.27,.88,.25,'fθ frozen\n8-channel encoder\n+ box head',PINK,ORANGE,14,weight='bold'); arrow(ax,(.5,.6),(.5,.53),TEAL); ax.set_title('F  fixed refiner',fontsize=16,weight='bold')
ax=fig.add_subplot(gs[2,4]); ax.axis('off'); rounded(ax,.06,.62,.88,.24,'mean box\n= (1/25) Σ b̂(q,z)',MINT,GREEN,14,weight='bold'); rounded(ax,.06,.26,.88,.24,'confidence +\ncandidate order fixed',MINT,GREEN,14); ax.text(.5,.03,'No labels • no gradients',ha='center',color=RED,weight='bold',fontsize=13); arrow(ax,(.5,.60),(.5,.53),GREEN)
# arrows between blocks
for a,b in [((.20,.69),(.26,.69)),((.39,.69),(.45,.69)),((.58,.69),(.64,.69)),((.77,.69),(.83,.69))]: arrow(fig.axes[0],a,b,NAVY)
save(fig,'method_architecture_v2.png')

# 2. physics encoding as a vertical signal path + channel tensor
fig=plt.figure(figsize=(16,8),facecolor='white'); gs=fig.add_gridspec(2,4,height_ratios=[1,1.05],hspace=.38,wspace=.28)
fig.text(.03,.955,'From SAR amplitude to a gain-invariant localization tensor',fontsize=20,weight='bold',color='#000000')
fig.text(.03,.925,'The same reference-conditioned gain is applied before the local contrast channels are formed.',fontsize=14,color=GRAY)
# images top
for j,(im,title) in enumerate([(np.log1p(np.maximum(vv,0)),'VV log-amplitude'),(np.log1p(np.maximum(vh,0)),'VH log-amplitude')]):
  ax=fig.add_subplot(gs[0,j]); lo,hi=np.percentile(im,[1,99]); ax.imshow(np.clip((im-lo)/(hi-lo+1e-9),0,1),cmap='gray'); ax.set_title(title,fontsize=16,weight='bold'); ax.axis('off')
ax=fig.add_subplot(gs[0,2]); ax.axis('off'); rounded(ax,.05,.60,.9,.24,'Aᶜ = exp(max(pᶜ + 4.5, 0)) − 1',PALE,'#BF9000',15,weight='bold'); rounded(ax,.05,.20,.9,.24,'bᶜ = median(Aᶜ on ring)',MINT,GREEN,13); arrow(ax,(.5,.58),(.5,.46),ORANGE); ax.set_title('Radiometric decode',fontsize=16,weight='bold')
ax=fig.add_subplot(gs[0,3]); overlay_scene(ax,vis,boxes,0,'Reference statistics',refs,title_fontsize=16); ax.set_xlim(max(0,cx-150),min(vis.shape[1],cx+150)); ax.set_ylim(min(vis.shape[0],cy+150),max(0,cy-150))
# bottom flow
ax=fig.add_subplot(gs[1,:]); ax.set_xlim(0,16); ax.set_ylim(0,4.2); ax.axis('off')
steps=[('1','gᶜ = median(rⱼ)','disjoint scene\nblocks',GREEN),('2','γᶜ = aˢᶜ/[gᶜeᵖ+ε]','q,z perturbation\nfor 25 views',TEAL),('3','Δᶜ = log(1+Aᶜγᶜ)\n− log(1+bᶜγᶜ)','ship–background\ncontrast',ORANGE),('4','Φ = [p−4.5, Δ,\nmin u, max u, u] × V','8-channel\ninput tensor',NAVY)]
for i,(n,formula,desc,col) in enumerate(steps):
  x=.2+i*4.0; rounded(ax,x,.95,3.25,2.25,f'{n}\n{formula}\n\n{desc}', '#F8FBFE' if i!=2 else PINK,col,15,weight='bold')
  if i<3: arrow(ax,(x+3.3,2.08),(x+3.9,2.08),NAVY,1.8)
# tensor stripes
for i,l in enumerate(['VV','VH','ΔVV','ΔVH','min u','max u','uVV','uVH']):
 x=.4+i*1.87; ax.add_patch(Rectangle((x,.25),1.45,.38,facecolor=plt.cm.Blues(.28+.065*i),edgecolor='white')); ax.text(x+.72,.44,l,ha='center',va='center',fontsize=13,color='white' if i<4 else NAVY,weight='bold')
ax.text(8,.08,'polarization + contrast + validity mask',ha='center',fontsize=14,color=GRAY)
save(fig,'method_physics_encoding_v2.png')

# 3. geometry and disjoint-reference guarantee
fig=plt.figure(figsize=(16,8),facecolor='white'); gs=fig.add_gridspec(2,3,height_ratios=[1.15,.9],hspace=.36,wspace=.3)
fig.text(.03,.955,'Disjoint reference geometry and proposal-local coordinate system',fontsize=20,weight='bold',color='#000000')
fig.text(.03,.925,'The candidate support, local ring and scene reference blocks are separated before the gain is estimated.',fontsize=14,color=GRAY)
ax=fig.add_subplot(gs[0,:2]); overlay_scene(ax,vis,boxes,0,'A  scene support and eligible reference blocks',refs,title_fontsize=16); ax.set_xlim(0,vis.shape[1]); ax.set_ylim(vis.shape[0],0); ax.text(.02,.04,'red proposal support   dashed green ring   green squares eligible refs',transform=ax.transAxes,color='white',fontsize=14,bbox=dict(facecolor='black',alpha=.55,pad=4)); ax.set_xticks([]); ax.set_yticks([])
# geometry diagram
ax=fig.add_subplot(gs[0,2]); ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis('off'); ax.set_title('B  local geometry',fontsize=16,weight='bold')
ax.add_patch(Rectangle((3,3),4,3,fill=False,edgecolor=RED,linewidth=2)); ax.add_patch(Rectangle((2,2),6,5,fill=False,edgecolor=GREEN,linestyle='--',linewidth=2)); ax.add_patch(Circle((5,4.5),.12,color=RED)); ax.text(5,4.5,'mᵢ',ha='left',va='bottom',color=RED,fontsize=14); ax.add_patch(Rectangle((.5,7.5),1,1,fill=False,edgecolor=GREEN,linewidth=1.8)); ax.text(1.65,8,'mⱼ',va='center',color=GREEN,fontsize=14); arrow(ax,(1.6,8),(4.2,6.2),GREEN); ax.text(5,1,'|mⱼ−mᵢ| ≥ wᵢ + 4.25\non at least one axis',ha='center',color='#000000',weight='bold',fontsize=14)
# bottom formula and transformations
for i,(title,txt,col) in enumerate([('Proposal coordinates','dᵢ = (x₁,y₁,x₂,y₂,s)\n64×64 proposal frame',PALE),('Ring statistics','R(dᵢ) ∩ Vᵢ\nbᶜ = median(Aᶜ)',MINT),('Reference denominator','O(dᵢ) = eligible blocks\ngᶜ = median(rⱼ)',MINT)]):
 ax=fig.add_subplot(gs[1,i]); ax.axis('off'); rounded(ax,.05,.20,.9,.62,f'{title}\n\n{txt}',col,GREEN if i>0 else '#BF9000',14,weight='bold')
 if i<2: arrow(fig.axes[-1],(.93,.51),(1.03,.51),NAVY)
save(fig,'method_geometry_v2.png')

# 4. data protocol
fig,axs=plt.subplots(1,2,figsize=(15,5),facecolor='white'); fig.suptitle('Experimental protocol and evaluation partitions',fontsize=14,weight='bold',color='#000000')
parts=['OSSDD\ncal/holdout/fresh','OSSDD\nnew','OSSDD\nblind','DSSDD\nexternal','DSSDD\nrescaled']; imgs=[790,297,600,380,380]; colors=[BLUE,TEAL,GREEN,ORANGE,PURPLE]
axs[0].bar(parts,imgs,color=colors,edgecolor='white'); axs[0].set_ylabel('Images'); axs[0].set_title('Image counts by partition',weight='bold'); axs[0].grid(axis='y',alpha=.25)
for x,v in enumerate(imgs): axs[0].text(x,v+18,str(v),ha='center',weight='bold')
metrics=['5 seeds','2 pol.','4 splits','25 views','247,712\ncandidates']; vals=[5,2,4,25,247712]
axs[1].axis('off'); axs[1].set_xlim(0,5); axs[1].set_ylim(0,1)
for i,(m,v) in enumerate(zip(metrics,vals)):
  rounded(axs[1],i+.05,.32,.9,.38,f'{m}\n{v:,}' if isinstance(v,int) else f'{m}\n{v}',LIGHT,[BLUE,TEAL,GREEN,ORANGE,PURPLE][i],12,weight='bold')
axs[1].set_title('Fixed evaluation controls',weight='bold'); save(fig,'exp_dataset_protocol_v2.png')

# 5. actual intermediate pipeline
fig,axs=plt.subplots(2,4,figsize=(16,8),facecolor='white'); fig.suptitle('Concrete DSSDD intermediate process used to form calibrated views',fontsize=14,weight='bold',color='#000000')
axs=axs.ravel(); overlay_scene(axs[0],vis,boxes,0,'1  scene + labels',refs); axs[0].text(.02,.03,'000054 • 23 ships',transform=axs[0].transAxes,color='white',fontsize=10,bbox=dict(facecolor='black',alpha=.55,pad=2)); c,_,_=chip(vis,sel,32); axs[1].imshow(c,cmap='gray'); axs[1].add_patch(Rectangle((32-(sel[2]-sel[0])/2,32-(sel[3]-sel[1])/2),sel[2]-sel[0],sel[3]-sel[1],fill=False,edgecolor=RED,linewidth=2)); axs[1].add_patch(Rectangle((8,8),48,48,fill=False,edgecolor=GREEN,linestyle='--',linewidth=1.5)); axs[1].set_title('2  64×64 chip + ring',weight='bold'); axs[1].axis('off');
# refs crop
refcrop=vis[max(0,int(cy-100)):min(vis.shape[0],int(cy+100)),max(0,int(cx-100)):min(vis.shape[1],int(cx+100))]; axs[2].imshow(refcrop,cmap='gray'); axs[2].set_title('3  disjoint reference region',weight='bold'); axs[2].axis('off')
# channels
for idx,(name,arr) in enumerate([('4  VV',vv),('5  VH',vh)]):
 lo,hi=np.percentile(arr,[1,99]); axs[idx+3].imshow(np.clip((arr-lo)/(hi-lo+1e-9),0,1),cmap='gray'); axs[idx+3].set_title(name,weight='bold'); axs[idx+3].axis('off')
# gains
raw=np.expm1(c)
for j,gain in enumerate([.7,1.0,1.4]):
 v=np.log1p(raw*gain); lo,hi=np.percentile(v,[1,99]); axs[j+5].imshow(np.clip((v-lo)/(hi-lo+1e-9),0,1),cmap='gray'); axs[j+5].add_patch(Rectangle((32-(sel[2]-sel[0])/2,32-(sel[3]-sel[1])/2),sel[2]-sel[0],sel[3]-sel[1],fill=False,edgecolor=ORANGE,linewidth=1.6)); axs[j+5].set_title(f'{6+j}  gain {gain:.1f}',weight='bold'); axs[j+5].axis('off')
save(fig,'exp_intermediate_pipeline_v2.png')

# 6 controls
ctrl=pd.DataFrame({'method':['upstream','source refiner','independent gain','scene ref','uniform ref','consistency','nobin'],'external':[9.10,.94,16.54,21.67,21.79,21.58,21.89],'rescaled':[13.98,1.05,18.36,22.93,23.00,22.66,23.20]})
fig,ax=plt.subplots(figsize=(13,5),facecolor='white'); x=np.arange(len(ctrl)); w=.36; ax.bar(x-w/2,ctrl.external,w,label='DSSDD external',color=ORANGE); ax.bar(x+w/2,ctrl.rescaled,w,label='DSSDD rescaled',color=PURPLE); ax.set_xticks(x,ctrl.method,rotation=20,ha='right'); ax.set_ylabel('AP50:95'); ax.set_title('Frozen-candidate radiometric controls',fontsize=14,weight='bold',color='#000000'); ax.grid(axis='y',alpha=.25); ax.legend(frameon=False); save(fig,'exp_radiometric_controls_v2.png')

# 7 TTA scores heatmap
allv=pd.read_csv(ROOT/'code/pilot/phase19/tta/all_scores.csv'); sm=allv[allv['mode'].isin(['baseline','mean'])].groupby(['split','mode'])[['ap50','ap75','map5095']].mean().reset_index(); splits=['new','blind','external','rescaled']; metrics=['ap50','ap75','map5095'];
fig,axs=plt.subplots(1,3,figsize=(15,5),facecolor='white'); fig.suptitle('Centre-view baseline and 25-view reference-conditioned mean',fontsize=14,weight='bold',color='#000000')
for k,m in enumerate(metrics):
 mat=np.array([[sm[(sm['split']==sp)&(sm['mode']==mo)][m].iloc[0] for mo in ['baseline','mean']] for sp in splits]); im=axs[k].imshow(mat,cmap='Blues',aspect='auto'); axs[k].set_xticks([0,1],['centre','25-view']); axs[k].set_yticks(range(4),splits); axs[k].set_title(m.upper().replace('MAP5095','AP50:95'),weight='bold');
 for i in range(4):
  for j in range(2): axs[k].text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',color='white' if mat[i,j]>65 else NAVY,weight='bold')
fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.8,label='score'); save(fig,'exp_tta_scores_v2.png')

# 8 views
ab=pd.read_csv(ROOT/'code/pilot/phase19/tta/ablate.csv'); g=ab.groupby(['split','views'])[['ap50','ap75','map5095']].mean().reset_index(); fig,axs=plt.subplots(1,2,figsize=(14,5),facecolor='white'); fig.suptitle('Counterfactual view-count response',fontsize=14,weight='bold',color='#000000')
for sp,col in zip(splits,[BLUE,GREEN,ORANGE,PURPLE]): q=g[g['split']==sp].sort_values('views'); axs[0].plot(q.views,q.map5095,'o-',label=sp,color=col,lw=2,ms=6)
axs[0].set_xlabel('Views per proposal'); axs[0].set_ylabel('AP50:95'); axs[0].set_xticks([1,3,9,25]); axs[0].grid(alpha=.25); axs[0].legend(frameon=False,ncol=2); axs[0].set_title('Localization response',weight='bold')
for sp,col in zip(['external','rescaled'],[ORANGE,PURPLE]): q=g[g['split']==sp].sort_values('views'); axs[1].plot(q.views,q.ap50,'o-',label=f'{sp} AP50',color=col,lw=2); axs[1].plot(q.views,q.ap75,'s--',label=f'{sp} AP75',color=col,alpha=.75)
axs[1].set_xlabel('Views per proposal'); axs[1].set_ylabel('score'); axs[1].set_xticks([1,3,9,25]); axs[1].grid(alpha=.25); axs[1].legend(frameon=False,ncol=2); axs[1].set_title('External conditions',weight='bold'); save(fig,'exp_view_count_v2.png')

# 9 quantization
labels=['both float','pixels int8','denom int8','both int8']; vals=[19.495,20.407,20.124,21.583]; fig,ax=plt.subplots(figsize=(10,5),facecolor='white'); bars=ax.bar(labels,vals,color=[BLUE,TEAL,ORANGE,PURPLE]); ax.set_ylabel('AP50:95'); ax.set_title('Crossed amplitude–denominator quantization intervention',fontsize=14,weight='bold',color='#000000'); ax.grid(axis='y',alpha=.25); [ax.text(b.get_x()+b.get_width()/2,b.get_height()+.15,f'{v:.3f}',ha='center',weight='bold') for b,v in zip(bars,vals)]; ax.text(.03,.03,'interaction contrast = +0.548 points',transform=ax.transAxes,color=RED,weight='bold'); save(fig,'exp_quantization_v2.png')

# 10 residual
phys=pd.read_csv(ROOT/'code/pilot/phase19/phys/residual_scores.csv').groupby('split')[['ap50','ap75','map5095']].mean(); edge=pd.read_csv(ROOT/'code/pilot/phase19/edge/scores.csv').groupby('split')[['ap50','ap75','map5095']].mean(); base=allv[allv['mode']=='baseline'].groupby('split')[['ap50','ap75','map5095']].mean(); dphys=phys-base; dedge=edge-base
fig,axs=plt.subplots(1,3,figsize=(15,5),facecolor='white'); fig.suptitle('Controlled residual-head ablations against the centre-view baseline',fontsize=14,weight='bold',color='#000000')
for ax,m,title in zip(axs,metrics,['AP50','AP75','AP50:95']): ax.bar(np.arange(4)-.18,dphys.loc[splits,m],.34,label='physical residual',color=GREEN); ax.bar(np.arange(4)+.18,dedge.loc[splits,m],.34,label='boundary residual',color=ORANGE); ax.axhline(0,color='black',lw=.8); ax.set_xticks(range(4),splits); ax.set_ylabel('paired Δ '+title); ax.grid(axis='y',alpha=.25); ax.set_title(title,weight='bold')
axs[0].legend(frameon=False); save(fig,'exp_residual_v2.png')

# 11 detector training
train=ROOT/'server_sota/yolo11s_ssdd-6/results.png'; fig,ax=plt.subplots(figsize=(13,6),facecolor='white'); ax.imshow(Image.open(train).convert('RGB')); ax.axis('off'); ax.set_title('YOLO11s detector reference training on the fixed SSDD split',fontsize=14,weight='bold',color='#000000'); save(fig,'exp_detector_training_v2.png')

# 12 detector test
fig,axs=plt.subplots(1,3,figsize=(16,5.8),facecolor='white'); fig.suptitle('Held-out SSDD detector test evidence',fontsize=14,weight='bold',color='#000000')
for ax,path,title in zip(axs,[ROOT/'server_sota/yolo11s_ssdd_test/BoxPR_curve.png',ROOT/'server_sota/yolo11s_ssdd_test/confusion_matrix.png',ROOT/'server_sota/yolo11s_ssdd_test/val_batch0_pred.jpg'],['Precision–recall curve','Confusion matrix','Predicted ship boxes']): ax.imshow(Image.open(path).convert('RGB')); ax.axis('off'); ax.set_title(title,weight='bold')
save(fig,'exp_detector_test_v2.png')

# 13 quality audit
fig,axs=plt.subplots(1,2,figsize=(12,5),facecolor='white'); fig.suptitle('Evaluation integrity checks',fontsize=14,weight='bold',color='#000000')
checks=['invalid boxes','reference fallback']; vals=[0,0]; bars=axs[0].bar(checks,vals,color=[GREEN,TEAL]); axs[0].set_ylim(0,1); axs[0].set_ylabel('count'); axs[0].set_title('Completed reference runs',weight='bold'); axs[0].grid(axis='y',alpha=.25); [axs[0].text(b.get_x()+b.get_width()/2,.05,'0',ha='center',weight='bold') for b in bars]
# paired deltas
mean=allv[allv['mode']=='mean']; bas=allv[allv['mode']=='baseline']; delta=(mean.groupby('split').map5095.mean()-bas.groupby('split').map5095.mean()).loc[splits]; bars=axs[1].bar(splits,delta,color=[BLUE,GREEN,ORANGE,PURPLE]); axs[1].axhline(0,color='black',lw=.8); axs[1].set_ylabel('paired mean ΔAP50:95'); axs[1].set_title('Calibration effect by split',weight='bold'); axs[1].grid(axis='y',alpha=.25); [axs[1].text(b.get_x()+b.get_width()/2,b.get_height()+(.08 if b.get_height()>=0 else -.18),f'{v:+.2f}',ha='center',weight='bold') for b,v in zip(bars,delta)]
save(fig,'exp_integrity_audit_v2.png')

# 14 inference cost
fig,ax=plt.subplots(figsize=(10,5),facecolor='white'); views=np.array([1,3,9,25]); ax.plot(views,views,'o-',lw=2.5,color=TEAL,ms=8); ax.fill_between(views,views,alpha=.12,color=TEAL); ax.set_xticks(views); ax.set_xlabel('Counterfactual views per proposal'); ax.set_ylabel('Relative refiner evaluations'); ax.set_title('Inference cost scales with the selected view count',fontsize=14,weight='bold',color='#000000'); ax.grid(alpha=.25); ax.text(1.4,21,'25-view mean used for final external analysis',color=RED,weight='bold'); save(fig,'exp_inference_cost_v2.png')
print('generated',len(list(OUT.glob('*.png'))),'figures in',OUT)
