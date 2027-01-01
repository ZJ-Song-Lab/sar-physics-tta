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
    start(300)
    header(3,9,lang('(a)  Proposal and scene context','(a)  候选框与场景背景'))
    header(168,9,lang('(b)  Paired gain views','(b)  共享增益视图'))
    header(349,9,lang('(c)  Box aggregation','(c)  坐标聚合'))
    rect(2,20,155,147,'#F6F9FC',G)
    rect(166,20,171,147,LT,'#9ECBC3')
    rect(346,20,143,147,'#F6F9FC',G)
    scene(9,57,69,True)
    text(43,46,'DSSDD')
    text(43,137,lang('Fixed proposal','固定候选框'))
    dot(86,91,B)
    line([(78,91),(86,91)],B)
    arrow((86,91),(86,54),(95,54),c=B)
    arrow((86,91),(86,124),(95,124),c=B)
    chip(96,32,44,[(D['proposal_chip'],'#FFA252')])
    text(118,85,lang('Chip + ring','切片与环带'))
    scene(96,102,44,True)
    text(118,156,lang('Off-crop blocks','窗外参考块'))
    arrow((140,54),(177,54),c=T)
    arrow((140,124),(176,124),c=T)
    node(178,37,67,34,lang('Chip and ring\namplitudes','切片幅度\n环带背景'),ec=T)
    node(177,107,68,34,lang('Scene median\nSource anchor','场景中位数\n与源域锚点'),ec=T)
    text(292,32,lang('5 × 5 shifts','5 × 5 偏移'),True)
    qs=D['q'][None,:]+D['z'][::-1,None]
    for i,j in np.ndindex(5,5):
        rect(265+j*11,43+i*11,10.4,10.4,div((1.2-qs[i,j])/2.4),'none',z=6)
    rect(287,65,10.4,10.4,'none',T,1.3,7)
    arrow((245,54),(250,54),(250,116),(258,116),c=T)
    arrow((245,124),(258,124),c=T)
    arrow((292,98),(292,108),c=T)
    node(259,109,67,30,lang('Shared gain\n8 channels','共享增益\n8 通道'),ec=T)
    text(252,155,lang('13 distinct log shifts across 25 views','25 个视图对应 13 种对数偏移'))
    arrow((326,124),(354,124),c=T,lw=1.3)
    node(355,108,61,32,lang('Frozen CNN\n× 25','冻结网络\n× 25'),LB,B)
    arrow((385,108),(385,92),c=B)
    chip(356,34,57)
    for b in D['view_chips'].reshape(-1,4):
        outline(b,356,34,57,32,'#76DCD6',.42)
    arrow((413,62),(425,62),c=T)
    chip(426,34,56,[(D['mean_chip'],'#FFA252')])
    text(455,102,lang('Mean box','平均框'),True)
    text(454,122,lang('Score fixed','得分不变'))
    text(454,136,f"{D['score']:.4f}")
    text(451,155,lang('Fixed rank','次序不变'))
    line([(357,140),(357,175),(300,175),(300,191)],B,.75,'--')
    line([(414,140),(414,175),(482,175),(482,191)],B,.75,'--')
    header(3,179,lang('(d)  Frozen axial refiner shared by every view','(d)  全部视图共用的冻结轴向精修网络'))
    rect(2,191,487,106,LB,'#BCD0E2')
    node(9,214,50,32,lang('Conv\n8 → 24','卷积\n8 → 24'),ec=B)
    arrow((59,230),(69,230),c=B)
    node(70,214,51,32,lang('Stride 2\n24 → 64','步长 2\n24 → 64'),ec=B)
    arrow((121,230),(133,230),c=B)
    rect(128,198,101,68,'white','#9DB7CE')
    text(178,207,lang('Residual block × 2','残差块 × 2'),True)
    for x in [134,167]:
        node(x,220,24,20,'3 × 3',LB,B)
        arrow((x+24,230),(x+32,230),c=B)
    dot(130,230,B,1.5)
    arrow((130,230),(130,255),(209,255),(209,240),c=B)
    ax.add_patch(Circle((209,230),9,ec=B,fc=LB,lw=.8,zorder=5))
    text(209,230,'+',True)
    arrow((218,230),(236,230),c=B)
    node(237,214,44,32,lang('1 × 1\n64 → 16','1 × 1\n64 → 16'),ec=B)
    line([(281,230),(287,230)],B);dot(287,230,B,1.5)
    for y,t in zip([215,245],lang(['Mean','Max'],['均值','最大值'])):
        arrow((287,230),(287,y),(295,y),c=B)
        node(296,y-10,48,20,t,LT,T)
        line([(345,y),(351,y),(351,230)],T)
    dot(351,230,T,1.5)
    arrow((351,230),(361,230),c=T)
    node(362,212,71,36,lang('Shared MLP\n192 → 96 → 4','共享感知机\n192 → 96 → 4'),ec=T)
    arrow((433,230),(442,230),c=T)
    node(443,212,39,36,lang('Box\ndecode','坐标\n解码'),LO,O)
    text(119,281,lang('32 × 32 input  →  16 × 16 feature maps','32 × 32 输入  →  16 × 16 特征图'))
    text(362,281,lang('Axial pooling   /   1,024 values + 3 features per axis','双轴池化   /   每轴 1,024 个池化值与 3 个特征'))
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
    text(488,9,lang('DSSDD 000246   /   VV proposals   /   seed 3407','DSSDD 000246   /   VV 候选框   /   种子 3407'),ha='right')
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
    start(194)
    header(3,9,lang('(a)  Proposals at or above 0.05','(a)  得分不低于 0.05 的候选框'))
    header(292,9,lang('(b)  Share of positive scores','(b)  占正得分候选框的比例'))
    key(183,9,B,'VV');key(229,9,T,'VH')
    for i,s in enumerate(SPLITS):
        y=32+28*i
        text(4,y,s.title() if not ZH else ['新增集','盲测集','原候选','重缩放'][i],ha='left')
        for j,(pol,c) in enumerate(zip(['vv','vh'],[B,T])):
            a,n=counts.loc[(s,pol)]
            for x,w,t in [(53,181*n/50000,f'{n:,}'),(294,145*n/a/.5,f'{100*n/a:.1f}%')]:
                z=y-5.3+j*11
                rect(x,z-3.65,w,7.3,c,'none')
                text(x+w+4,z,t,ha='left')
    for x,w,labels in [(53,181,['0','25,000','50,000']),(294,145,['0%','25%','50%'])]:
        line([(x,138),(x+w,138)],N,.6)
        for j,label in enumerate(labels):
            mid=x+w*j/2
            line([(mid,138),(mid,141)],N,.6)
            text(mid,148,label)
    rect(2,160,487,31,LT,'#9ACABF')
    for x,v in [(74,lang('247,712 selected','入选 247,712 个')),(244,lang('0 invalid replacements','无效替换 0 次')),
                (410,lang('0 reference fallbacks','参考区回退 0 次'))]:
        text(x,175,v,True)
    save('exp_integrity_audit_v2')

if __name__=='__main__':
    for ZH in [False,True]:
        for render in (architecture,geometry,encoding,intermediate,response,activations,protocol,audit):
            render()


