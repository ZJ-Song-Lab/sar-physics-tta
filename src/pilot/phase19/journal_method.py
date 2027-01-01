"""Rebuild the dual-language vector figures from an actual frozen proposal and saved scores.
Units are bp at the final two-column width. No simulated SAR, detection labels or synthetic features.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.backends.backend_agg import FigureCanvasAgg

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'papers'/'figures_journal'
W=6.82*72
B,T,O='#265B88','#087F78','#C76225'
LB,LT,LO='#ECF3FA','#E6F5F1','#FFF2E5'
G,N='#CAD7E0','#425665'
cmap=LinearSegmentedColormap.from_list('intensity',['#0C243C','#265B88','#13837E','#A1DAD1','#FBFDFC'])
div=LinearSegmentedColormap.from_list('offset',[B,'#F7FAFC',O])
mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.size':9,
 'font.family':'Times New Roman','axes.unicode_minus':True,'text.parse_math':False,
 'pdf.compression':7,'savefig.facecolor':'white'})
D=dict(np.load(OUT/'data/case.npz',allow_pickle=False))
SPLITS=['new','blind','external','rescaled']
def lang(en,cn): return cn if ZH else en
def start(h):
    global fig,ax,labels
    labels=[]
    fig=plt.figure(figsize=(6.82,h/72),dpi=144)
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(h,0))
    ax.set_axis_off()
def text(x,y,s,head=False,ha='center',color='black'):
    family=['Times New Roman','SimHei' if head else 'SimSun'] if ZH else 'Times New Roman'
    p=ax.text(x,y,s,fontsize=10 if head else 9,fontweight='bold' if head else 'normal',
        family=family,color=color,va='center',ha=ha,zorder=12,linespacing=1.22)
    labels.append(p)
def header(x,y,s): text(x,y,s,True,'left')
def rect(x,y,w,h,fill='none',stroke=G,lw=.65,z=1,ls='-'):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=stroke,lw=lw,
                 linestyle=ls,zorder=z,joinstyle='miter'))
def line(path,col=N,lw=.85,ls='-',z=7):
    ax.plot(*zip(*path),color=col,lw=lw,ls=ls,zorder=z,solid_capstyle='round')
def dot(x,y,c=T,r=1.8):
    ax.add_patch(Circle((x,y),r,fc=c,ec='none',zorder=8))
def arrow(*path,c=N,lw=1):
    if len(path)>2: line(path[:-1],c,lw)
    ax.add_patch(FancyArrowPatch(path[-2],path[-1],arrowstyle='-|>',mutation_scale=8.4,
       lw=lw,color=c,shrinkA=0,shrinkB=0,zorder=8,joinstyle='miter'))
def node(x,y,w,h,s,fc='white',ec=G,bold=False):
    rect(x,y,w,h,fc,ec,.7,5)
    text(x+w/2,y+h/2,s,bold)
def raster(a,x,y,w,h=None,cm='gray',vmin=0,vmax=1,z=3):
    if h is None:h=w
    ax.imshow(a,cmap=cm,aspect='auto',origin='upper',extent=[x,x+w,y+h,y],
        vmin=vmin,vmax=vmax,interpolation='nearest',zorder=z)
def outline(b,x,y,w,dim,c,lw=1.05,ls='-',z=8):
    u,v,r,t=np.array(b)*w/dim
    rect(x+u,y+v,r-u,t-v,'none',c,lw,z,ls)
def chip(x,y,w,boxes=()):
    raster(D['chip'].mean(-1),x,y,w)
    for b,c in boxes: outline(b,x,y,w,32,c)
def scene(x,y,w,grid=False):
    raster(D['scene'],x,y,w)
    if grid:
        for b,ok in zip(D['refs'],D['eligible']):
            u,v,r,t=b*w/256
            rect(x+u+.5,y+v+.5,r-u-1,t-v-1,'#49DBC51C' if ok else '#FF9C4836',
                 '#6FEBD6' if ok else '#FFAD62',.48,5)
    outline(D['crop'],x,y,w,256,'white',.83,'--')
    outline(D['proposal'],x,y,w,256,'#FF983D',1.15)
def key(x,y,c,s,ls='-'):
    line([(x,y),(x+13,y)],c,1.65,ls)
    text(x+17,y,s,ha='left')
def save(stem):
    out=OUT/'zh' if ZH else OUT
    out.mkdir(exist_ok=True,parents=True)
    canvas=FigureCanvasAgg(fig); canvas.draw()
    boxes=[t.get_window_extent(canvas.get_renderer()) for t in labels]
    for i,a in enumerate(boxes):
        if not fig.bbox.contains(a.x0,a.y0) or not fig.bbox.contains(a.x1,a.y1):
            raise ValueError(('overflow',stem,labels[i].get_text()))
        for j,b in enumerate(boxes[:i]):
            if min(a.x1,b.x1)-max(a.x0,b.x0)>1 and min(a.y1,b.y1)-max(a.y0,b.y0)>1:
                raise ValueError(('collision',stem,labels[i].get_text(),labels[j].get_text()))
    for ext in ['pdf','png']:
        fig.savefig(out/f'{stem}.{ext}',dpi=400)
    plt.close(fig)

def architecture():
    """Three representative paths through the shared network. All 25 enter the mean."""
    start(302)
    assert D['tensors'].shape == (5,5,32,32,8)
    assert D['eligible'].size == 64 and D['ring'].sum() == 540
    np.testing.assert_allclose(D['view_boxes'].mean((0,1), dtype=np.float64), D['mean_box'], atol=2e-5)
    shifts = D['q'][None,:]+D['z'][::-1,None]
    assert len(np.unique(np.round(shifts, 3))) == 13

    def panel(x,y,w,h,label,fill=LB,edge='#A4BED3'):
        rect(x,y,w,h,'white',edge,.7)
        rect(x+.4,y+.4,w-.8,18,fill,'none')
        text(x+w/2,y+9.5,label,True)
    # Fixed input, two distinct spatial supports.
    panel(2,34,68,115,lang('SAR input','双极化 SAR'))
    scene(7,57,58)
    text(36,124,'VV / VH')
    text(36,139,lang('Fixed box','固定候选框'))
    line([(70,91),(78,91)],B)
    dot(78,91,B,1.65)
    arrow((78,91),(78,47),(86,47),c=B)
    arrow((78,91),(78,135),(86,135),c=B)
    panel(87,3,105,80,lang('Chip and ring','切片与环带'))
    chip(92,30,42,[(D['proposal_chip'],'#FFAD5B')])
    unit=42/32
    for i,j,w,h in [(0,0,32,5),(0,27,32,5),(0,5,5,22),(27,5,5,22)]:
        rect(92+i*unit,30+j*unit,w*unit,h*unit,'#42C5BC77','none',z=5)
    outline([5,5,27,27],92,30,42,32,'#7DE4D5',.72)
    text(162,39,lang('32 × 32 chip','32 × 32 切片'))
    text(162,53,lang('5 px ring','5 像素环带'))
    text(162,67,lang('Ring median','环带中位数'))
    panel(87,99,105,80,lang('Scene reference','场景网格参考'))
    scene(92,126,42,True)
    text(162,135,lang('8 × 8 grid','8 × 8 网格'))
    text(162,149,lang('Off-window','窗外参考块'))
    text(162,163,lang('Median','场景中位数'))
    # Each gain applies to the chip and ring together, independently by polarization.
    rect(205,3,284,176,'#F0F9F6','#99C6B8',.78)
    rect(205.5,3.5,283,18,'#DBF0E9','none')
    text(262,13,lang('Shared gain views','共享增益视图'),True)
    text(401,13,lang('One frozen network for all 25 views','25 个视图共享冻结网络'),True)
    text(239,32,lang('5 × 5 shifts','5 × 5 偏移'))
    for (i,j),v in np.ndenumerate(shifts):
        rect(217+j*9,41+i*9,8.55,8.55,div((1.2-v)/2.4),'none',z=4)
    rect(235,59,8.55,8.55,'none',T,1.05,6)
    arrow((239,86),(239,94),c=T)
    arrow((192,47),(199,47),(199,102),(211,102),c=T)
    arrow((192,135),(199,135),(199,117),(211,117),c=T)
    node(212,95,54,29,lang('Chip + ring\nscaling','切片与环带\n同步缩放'),ec=T)
    node(209,137,60,23,lang('Source anchor','源域锚点'),ec=T)
    arrow((239,137),(239,125),c=T)
    arrow((266,109),(276,109),c=T)
    text(295,60,lang('8 channels','8 通道'))
    # Eight real centre-view feature planes shown in a stack.
    for k in range(7,-1,-1):
        x,y=277+1.4*k,87-2.1*k
        low,high=((-4.5,3.5) if k<2 else (-3,3) if k<4 else (0,1))
        raster(D['tensor'][:,:,k].astype(float),x,y,29,cm='gray',vmin=low,vmax=high,z=22-2*k)
        rect(x,y,29,29,'none','#86B9AE',.55,z=23-2*k)
    text(295,127,'32 × 32')
    text(263,170,lang('25 views, 13 distinct shifts','25 个视图，13 种偏移'))
    # The three predictions come from q=0 and z=-0.8, 0, +0.8.
    line([(316,95),(323,95)],T);dot(323,95,T,1.5)
    line([(323,46),(323,144)],T)
    for y,j in zip([46,95,144],[0,2,4]):
        arrow((323,y),(330,y),c=T)
        node(331,y-11,48,22,lang('Fixed CNN','冻结网络'),LB,B)
        arrow((379,y),(388,y),c=B)
        chip(389,y-16,32,[(D['view_chips'][2,j],'#7EE7D3')])
        line([(421,y),(428,y)],T)
    for y in [70.5,119.5]:
        for z in (-3.3,0,3.3):dot(355,y+z,N,.87)
    line([(428,46),(428,144)],T);dot(428,95,T,1.5)
    arrow((428,95),(435,95),c=T)
    panel(436,59,48,87,lang('Mean box','平均框'),LO,'#D99766')
    chip(440,81,40,[(D['mean_chip'],'#FF9A43')])
    text(460,133,f"{D['score']:.4f}")
    text(456,161,lang('Score fixed','得分不变'))
    for a,b in [(332,217),(378,478)]:
        line([(a,155),(a,177),(b,193)],B,.7,'--')
    # Expanded refiner. Two residual blocks, one projection, and a shared per-axis readout.
    rect(2,193,487,106,'#F3F7FB','#ACC2D5')
    header(7,184,lang('Frozen axial refiner','冻结轴向精修网络'))
    def block(x, num):
        rect(x,205,79,72,'white','#9CB6CA')
        text(x+39.5,215,lang(f'Residual {num}',f'残差块 {num}'),True)
        for z in (4,30):
            node(x+z,231,19,19,'3×3',LB,B)
            arrow((x+z+19,240.5),(x+z+25.5,240.5),c=B,lw=.8)
        dot(x-4,240.5,B,1.3)
        arrow((x-4,240.5),(x-4,266),(x+64,266),(x+64,249.5),c=B,lw=.85)
        ax.add_patch(Circle((x+64,240.5),8.5,fc=LB,ec=B,lw=.8,zorder=5))
        text(x+64,240.5,'+',True)
    panel(8,205,49,72,lang('Conv','卷积'))
    text(32.5,233,'8 → 24')
    arrow((32.5,241),(32.5,249),c=B,lw=.8)
    text(32.5,257,'24 → 64')
    text(32.5,269,lang('Stride 2','步长 2'))
    arrow((57,240.5),(69,240.5),c=B)
    block(66,1)
    arrow((138.5,240.5),(157,240.5),c=B)
    block(154,2)
    arrow((226.5,240.5),(239,240.5),c=B)
    node(240,223,39,35,lang('1 × 1\n64 → 16','1 × 1\n64 → 16'),ec=B)
    line([(279,240.5),(285,240.5)],B);dot(285,240.5,B,1.5)
    rect(288,205,67,72,'#E1F2EE','#92B9B2')
    text(321.5,215,lang('Axial pool','双轴池化'),True)
    for y,t in zip([234,260],lang(['Mean','Max'],['均值','最大值'])):
        arrow((285,240.5),(285,y),(294,y),c=T,lw=.85)
        node(295,y-9,53,18,t,ec=T)
        line([(348,y),(358,y),(358,240.5)],T)
    dot(358,240.5,T,1.5)
    arrow((358,240.5),(366,240.5),c=T)
    panel(367,205,70,72,lang('Shared MLP','共享感知机'),LO,'#D99766')
    text(402,233,'1,027 → 192')
    text(402,249,'192 → 96')
    text(402,265,'96 → 4')
    arrow((437,240.5),(445,240.5),c=O)
    node(446,222,37,37,lang('Box\ndecode','预测框\n解码'),LO,O)
    text(122,288,lang('32 × 32 input  →  16 × 16 feature maps','32 × 32 输入  →  16 × 16 特征图'))
    text(363,288,lang('Per axis   /   1,024 pooled values + 3 proposal features','每轴输入 1,024 个池化值与 3 个候选框特征'))
    save('method_architecture_v2')


def geometry():
    start(219)
    header(3,9,lang('(a)  Scene grid','(a)  场景参考网格'))
    header(181,9,lang('(b)  Local ring','(b)  局部环带'))
    header(329,9,lang('(c)  Eligible block amplitudes','(c)  入选块的幅度分布'))
    scene(3,23,161,True)
    box=D['crop']*161/256
    for k,yy in [(1,36),(3,169)]:
        line([(3+box[2],23+box[k]),(181,yy)],'#798E9F',.72,'--')
    chip(181,36,133)
    unit=133/32
    for i,j,w,h in [(0,0,32,5),(0,27,32,5),(0,5,5,22),(27,5,5,22)]:
        rect(181+i*unit,36+j*unit,w*unit,h*unit,'#3ACAB777','none',z=5)
    outline([5,5,27,27],181,36,133,32,'#7AF0D9',.93)
    outline(D['proposal_chip'],181,36,133,32,'#FF9939',1.3)
    text(247,26,lang('32 × 32 samples','32 × 32 采样点'))
    text(247,180,lang('540 ring samples','540 个环带采样点'))
    key(5,196,T,lang('Eligible (60)','入选 (60)'))
    key(91,196,O,lang('Excluded (4)','排除 (4)'))
    key(5,210,N,lang('2× crop','两倍采样窗'),'--')
    key(182,202,O,lang('Proposal','候选框'))
    key(251,202,T,lang('Ring','环带'))
    for c,(p,col,y) in enumerate([('VV',B,23),('VH',T,113)]):
        rect(328,y,161,83,LB if not c else LT,G)
        vals,counts=np.unique(D['ref_amp'][D['eligible'],c],return_counts=True)
        text(336,y+12,p,True,'left')
        text(480,y+12,lang('Block count','参考块数'),ha='right')
        for j,(v,count) in enumerate(zip(vals,counts)):
            yc=y+31+j*17
            text(336,yc,f'{v:.4f}',ha='left')
            rect(370,yc-4.6,90*count/60,9.2,col,'none')
            text(375+90*count/60,yc,str(count),ha='left')
        text(408,y+69,lang('Scene median','场景中位数')+f"  {D['g'][c]:.4f}",True)
    text(408,208,lang('Both channels positive','两个极化通道均为正'))
    save('method_geometry_v2')

def encoding():
    start(254)
    header(3,9,lang('(a)  Polarization inputs','(a)  双极化输入'))
    header(120,9,lang('(b)  One gain per polarization','(b)  每个极化通道共享同一增益'))
    header(347,9,lang('(c)  Local contrast','(c)  局部对比度'))
    rect(2,20,107,120,LB,G)
    for k,pol in enumerate(['VV','VH']):
        x=8+50*k
        raster(D['chip'][:,:,k],x,30,45)
        text(x+22.5,85,pol)
    text(55,105,lang('Ring median','环带中位数'),True)
    text(55,123,'  /  '.join(f'{v:.4f}' for v in D['b']))
    rect(119,20,216,120,LT,'#AACFC8')
    node(128,30,65,29,lang('Chip amplitude','切片幅度'),ec=B)
    node(128,101,65,29,lang('Ring amplitude','环带幅度'),ec=B)
    arrow((109,45),(127,45),c=B)
    arrow((109,116),(127,116),c=B)
    for y in [45,116]:
        arrow((193,y),(214,y),c=B)
        ax.add_patch(Circle((224,y),9.3,ec=T,fc='white',lw=.9,zorder=5))
        text(224,y,'×',True)
        arrow((233.5,y),(255,y),c=T)
        node(256,y-14,68,28,'log (1 + ·)',ec=T)
    node(145,70,159,21,lang('Gain','增益')+f"    VV {D['gain'][2,2,0]:.1f}    VH {D['gain'][2,2,1]:.1f}",'white',T)
    arrow((224,70),(224,55),c=T); arrow((224,91),(224,106),c=T)
    arrow((324,45),(360,45),(360,65),c=T)
    arrow((324,116),(360,116),(360,96),c=T)
    node(344,66,32,29,'Δ',LO,O,True)
    text(370,55,'+',True)
    text(370,105,'−',True)
    arrow((376,80),(393,80),c=O)
    node(394,65,92,30,lang('Bounded response','有界响应'),LO,O)
    text(440,44,lang('Chip minus ring','切片减环带'))
    text(440,115,lang('Clip to [0, 1]','裁剪至 [0, 1]'))
    header(3,155,lang('(d)  Encoded channels in network order','(d)  按网络输入顺序排列的八个通道'))
    text(488,155,lang('Valid pixels only','仅保留有效像素'),ha='right')
    for k,lab in enumerate(['VV','VH','Δ VV','Δ VH',lang('min u','最小响应'),lang('max u','最大响应'),'u VV','u VH']):
        x=4+k*61.15
        a=D['tensor'][...,k].astype(float)
        v,cm=((-4.5,3.5),'gray') if k<2 else (((-3,3),div) if k<4 else ((0,1),cmap))
        raster(a,x,171,55,cm=cm,vmin=v[0],vmax=v[1])
        text(x+27.5,239,lab)
    for x,w,c in [(4,116.15,B),(126.3,116.15,O),(248.6,238.45,T)]:
        line([(x,249),(x+w,249)],c,1.7)
    save('method_physics_encoding_v2')

def intermediate():
    start(279)
    header(3,9,lang('Fixed centre q = 0','固定中心 q = 0'))
    text(488,9,lang('Representative DSSDD proposal   /   VV stream','代表性 DSSDD 候选框   /   VV 候选流'),ha='right')
    rect(233,20,82,257,LT,'#8AC5B8')
    for iy,s in enumerate([lang('VV log\namplitude','VV 对数\n幅度'),lang('VH log\namplitude','VH 对数\n幅度'),lang('Predicted\nbox','预测框')]):
        text(29,86+69*iy,s,True)
    for j,z in enumerate(D['z']):
        x=69+j*86
        text(x+33,30,'z = '+(f'{z:+.1f}' if z else '0').replace('-','−'),True)
        text(x+33,45,lang('VV gain ','VV 增益 ')+f"{D['gain'][2,j,0]:.1f}")
        for k in range(2):
            raster(D['scaled_log'][2,j,:,:,k],x,54+69*k,65,cm='gray',vmin=0,vmax=8)
        chip(x,192,65,[(D['view_chips'][2,j],'#FF9F44')])
        w=D['view_chips'][2,j,2]-D['view_chips'][2,j,0]
        text(x+32.5,268,f'{w:.2f} px')
    text(29,268,lang('Width','框宽'),True)
    save('exp_intermediate_pipeline_v2')

def response():
    start(210)
    header(3,9,lang('(a)  Coordinates across the 25 views','(a)  25 个视图的框坐标'))
    header(324,9,lang('(b)  Aggregated box','(b)  聚合结果'))
    xs=np.round((D['q'][:,None]+D['z'][None,:]).flatten(),3)
    ch=D['view_chips'].reshape(-1,4)
    for k,cols in enumerate([(0,1),(2,3)]):
        x=24+155*k
        m,n=[(6,12),(21,29)][k]
        ys=lambda a: 151-(a-m)*105/(n-m)
        xx=lambda a: x+(a+1.2)*123/2.4
        for a in np.linspace(m,n,3):
            line([(x,ys(a)),(x+123,ys(a))],G,.6)
            text(x-6,ys(a),f'{a:.0f}',ha='right')
        for a in [-1.2,0,1.2]:
            text(xx(a),163,str(a).replace('-','−'))
        line([(xx(0),46),(xx(0),151)],N,.65,'--')
        for j,c in zip(cols,[B,T]):
            pts=[(xx(a),ys(ch[xs==a,j].mean())) for a in np.unique(xs)]
            line(pts,c,1.15)
            for a,b in pts: dot(a,b,c,1.9)
        key(x,29,B,lang(['Left','Right'][k],['左边界','右边界'][k]))
        key(x+65,29,T,lang(['Top','Bottom'][k],['上边界','下边界'][k]))
    text(159,185,lang('Log shift q + z','对数偏移 q + z'))
    text(159,201,lang('Box edges in 32 × 32 chip coordinates','边界坐标采用 32 × 32 切片尺度'))
    chip(340,24,128,[(D['center_chip'],'#6FEBD6'),(D['mean_chip'],'#FF9F44')])
    key(327,166,T,lang('Centre','中心视图'));key(403,166,O,lang('Mean of 25','25 框均值'))
    text(405,185,lang('Mean width × height','平均框宽 × 高'))
    w,h=D['mean_chip'][2:]-D['mean_chip'][:2]
    text(405,201,f'{w:.2f} × {h:.2f} px',True)
    save('exp_case_response')


def activations():
    # Replay the actual frozen trunk on CPU. Cross-check its two-axis projection and coordinates.
    import torch
    from common import loadnet
    net=loadnet('nobin',int(D['seed']),'cpu')
    p=torch.tensor(D['tensor'])[None]
    d=torch.tensor([*D['proposal64'],D['score'].item()],dtype=torch.float32)[None]
    h=p.float().permute(0,3,1,2)
    feats=[]
    with torch.inference_mode():
        for block in net.trunk:
            h=block(h)
            feats.append(h[0].square().mean(0).sqrt().numpy())
        pooled=[getattr(h,m)(k)[0].numpy() for k in [2,3] for m in ['mean','amax']]
        xy=net(p,d)[0].numpy()*4
    np.testing.assert_allclose(xy,D['center_box'],rtol=0,atol=2e-5)
    np.savez_compressed(OUT/'data'/'activations.npz',**{f'rms{k}':v for k,v in enumerate(feats)},
                        axial=np.stack(pooled),xyxy=xy)
    start(233)
    header(3,9,lang('(a)  Trunk response at the centre view','(a)  中心视图的主干响应'))
    text(487,9,lang('Channel RMS, each stage scaled to its maximum','通道均方根，逐层按最大值归一化'),ha='right')
    names=lang(['Conv 1','Stride 2','Residual 1','Residual 2','Projection'],['卷积 1','步长 2','残差块 1','残差块 2','通道投影'])
    for k,(v,title,dim) in enumerate(zip(feats,names,[24,64,64,64,16])):
        x=12+k*101
        raster(v,x,36,65,cm=cmap,vmax=v.max())
        text(x+32.5,26,title)
        text(x+32.5,112,f'{v.shape[0]} × {v.shape[1]} × {dim}')
        if k<4: arrow((x+70,68),(x+95,68),c=B)
    rect(2,126,487,105,LB,G)
    header(299,140,lang('(b)  Axial pooling','(b)  轴向池化'))
    line([(448,101),(448,104),(485,104),(485,122),(284,122),(284,133),(39.5,133)],T,.8)
    for i in range(4):
        x0=39.5+70*i
        dot(x0,133,T,1.4)
        arrow((x0,133),(x0,150),c=T,lw=.85)
    s=max(abs(np.stack(pooled)).max(),1e-5)
    for k,(v,t) in enumerate(zip(pooled,lang(['x mean','x max','y mean','y max'],['x 均值','x 最大值','y 均值','y 最大值']))):
        x=12+70*k
        raster(v,x,151,55,cm=div,vmin=-s,vmax=s)
        text(x+27.5,218,t)
    line([(281,151),(285,151),(285,206),(281,206)],B,.8)
    arrow((285,178),(303,178),c=B)
    node(304,158,82,41,lang('Shared MLP\nBox decoding','共享感知机\n边界框解码'),ec=B)
    arrow((386,178),(406,178),c=B)
    chip(407,143,69,[(D['center_chip'],'#FF9F44')])
    text(345,216,lang('1,024 + 3 inputs','1,024 + 3 个输入'))
    save('exp_axial_features')

def protocol():
    with np.load(HERE/'refs.npz') as r:
        assert [len(r[k]) for k in ['cal','holdout','fresh','new','blind','external']]==[117,119,554,297,600,380]
    start(191)
    header(3,9,lang('(a)  Source fitting','(a)  源域训练'))
    header(151,9,lang('(b)  Fixed proposal evaluation','(b)  固定候选框评估'))
    header(359,9,lang('(c)  Paired scoring','(c)  配对计分'))
    rect(2,20,136,169,LB,G)
    text(70,34,lang('OSSDD   /   790 images','OSSDD   /   790 幅'),True)
    for k,(n,s) in enumerate(zip([117,119,554],['cal','holdout','fresh'])):
        y=57+20*k
        text(9,y,s,ha='left')
        rect(46,y-4,53*n/554,8,B,'none')
        text(128,y,f'{n}',ha='right')
    arrow((70,109),(70,124),c=B)
    node(12,125,116,37,lang('Frozen refiners\n5 seeds','冻结精修网络\n5 个种子'),ec=B)
    text(70,176,lang('24 epochs per seed','每个种子训练 24 轮'))
    rect(149,20,197,70,LB,G)
    text(247,34,lang('OSSDD development','OSSDD 开发集'),True)
    node(159,50,78,27,lang('New    297','新增集    297'),ec=B)
    node(257,50,78,27,lang('Blind    600','盲测集    600'),ec=B)
    rect(149,99,197,90,LT,'#A7CFC5')
    text(247,113,lang('DSSDD   /   380 images, 1,203 ships','DSSDD   /   380 幅，1,203 个船框'),True)
    # Same native scene in both columns. Use the top VV proposal from each source.
    with np.load(HERE.parent/'phase15/external_cache/rescaled.npz') as cache:
        rows=cache['3407_vv'][int(D['scene_index'])]
        rescaled=4*rows[np.argmax(rows[:,4]),:4]
    crop=D['crop']
    for x,b,t in [(158,D['proposal'],lang('External','原候选')),(256,rescaled,lang('Rescaled','重缩放'))]:
        a=(b-np.tile(crop[:2],2))*32/np.tile(crop[2:]-crop[:2],2)
        chip(x+18,139,45,[(a,'#FFA252')])
        text(x+40.5,130,t)
    rect(358,20,131,169,'#F7F9FB',G)
    frame=pd.read_csv(HERE/'tta/all_scores.csv')
    a=frame[(frame.split=='external')&(frame['mode']=='baseline')].pivot(index='seed',columns='pol',values='map5095')
    text(423,34,lang('External   /   AP50:95','原候选   /   AP50:95'),True)
    xp=[375,406,435,468]
    for x,t in zip(xp,[lang('Seed','种子'),'VV','VH',lang('Mean','均值')]):text(x,54,t)
    rect(453,62,30,84,LT,'none')
    line([(365,62),(483,62)],N,.55)
    for k,(seed,values) in enumerate(a.iterrows()):
        for x,t in zip(xp,[str(seed),f'{values.vv:.2f}',f'{values.vh:.2f}',f'{values.mean():.2f}']):
            text(x,72+16*k,t)
    arrow((468,146),(468,155),c=T)
    node(364,156,119,24,lang('5-seed mean','五种子均值')+f'    {a.mean(axis=1).mean():.3f}',LT,T,True)
    save('exp_dataset_protocol_v2')

def audit():
    frames=[]
    for s in SPLITS:
        d=pd.read_csv(HERE/f'audit_{s}.csv')
        d=d[(d['mode']=='raw')&(d.rounded==0)].copy()
        assert len(d)==10 and d['selected'].sum()>0
        frames.append(d)
    counts=pd.concat(frames).groupby(['split','pol'])[['positive','selected']].sum()
    records=pd.read_csv(HERE/'tta/all_scores.csv')
    assert len(records)==200 and not records[['invalid','fallback']].to_numpy().any()
    assert counts.selected.sum()==247712
    start(168)
    header(3,9,lang('(a)  Proposals with score ≥ 0.05','(a)  得分 ≥ 0.05 的候选框数'))
    header(282,9,lang('(b)  Share of positive-score proposals','(b)  占正得分候选框的比例'))
    def marker(x,y,pol):
        c=B if pol=='vv' else N
        ax.add_patch(Circle((x,y),2.65,fc=c if pol=='vv' else 'white',
                            ec=c,lw=1.05,zorder=8))
    for x,pol in [(186,'vh'),(224,'vv')]:
        marker(x,9,pol)
        text(x+7,9,pol.upper(),ha='left')
    # Identical scales within each panel. Shape distinguishes streams in print.
    for origin,share in [(55,False),(282,True)]:
        for k in range(6):
            x=origin+35*k
            line([(x,23),(x,118)],'#DDE4E9',.45,z=2)
            line([(x,118),(x,121)],N,.55)
            text(x,129,f'{10*k}%' if share else f'{10000*k:,}')
        line([(origin,118),(origin+175,118)],N,.55)
    for i,s in enumerate(SPLITS):
        y=34+24*i
        text(4,y,s.title() if not ZH else ['新增集','盲测集','原候选','重缩放'][i],ha='left')
        for origin,share in [(55,False),(282,True)]:
            pair=[]
            for pol in ['vh','vv']:
                a,n=counts.loc[(s,pol)]
                value=n/a if share else n
                x=origin+175*value/(.5 if share else 50000)
                pair.append((x,pol,f'{value:.1%}' if share else f'{value:,}'))
            pair.sort()
            line([(x,y) for x,_,_ in pair],'#8094A3',1.15)
            for (x,pol,t),offset in zip(pair,[-6,6]):
                marker(x,y,pol)
                text(x+offset,y,t,ha='right' if offset<0 else 'left')
                labels[-1].set_bbox(dict(fc='white',ec='none',pad=.75))
    line([(3,142),(W-3,142)],G,.6)
    total=f'{counts.selected.sum():,}'
    for x,v in [(74,lang(f'{total} selected',f'入选 {total} 个')),
                (244,lang('0 invalid replacements','无效替换 0 次')),
                (410,lang('0 reference fallbacks','参考区回退 0 次'))]:
        text(x,155,v)
    save('exp_integrity_audit_v2')

if __name__=='__main__':
    for ZH in [False,True]:
        for render in (architecture,geometry,encoding,intermediate,response,activations,protocol,audit):
            render()
