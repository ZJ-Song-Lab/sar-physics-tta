from statistics19 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
navy,teal,red,gray='#132b46','#007a74','#cc592d','#536982'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#c3d3de','xtick.color':gray,'ytick.color':gray})
def draw():
    t=read('precision_contrasts.csv')
    a={(r['method'],r['split']):r for r in t if r['metric']=='map5095'}
    b={(r['mode'],r['contrast']):r for r in read('swap_effects.csv') if r['metric']=='map5095' and r['split']=='external'}
    fig=plt.figure(figsize=(12.2,6.3),facecolor='white')
    fig.text(.06,.918,'改变数字量化精度，船框定位会怎样？',fontproperties=bold,fontsize=19,color=navy)
    fig.text(.06,.858,'DSSDD  380 张图   /   固定原始候选与置信度   /   5 个种子，先平均 VV 和 VH，再平均种子',fontproperties=font,fontsize=11,color=gray)
    colors=[teal,red]
    keys=['nobin','pregrid']
    for j,(co,name) in enumerate(zip(colors,['训练时只做连续增益变换','训练时另加一次整数取整'])):
        x=.06+j*.28
        fig.add_artist(Line2D([x,x+.03],[.789,.789],lw=3,color=co,transform=fig.transFigure))
        fig.text(x+.038,.781,name,fontproperties=font,fontsize=11,color=co)
    p=fig.add_axes([.075,.244,.406,.408]);q=fig.add_axes([.57,.244,.39,.408])
    for ax,title in [(p,'A   推理时改变对数幅度步长'),(q,'B   将候选像素与背景分母分开替换')]:
        ax.set_title(title,fontproperties=bold,color=navy,loc='left',pad=17,size=12)
        ax.grid(axis='y',color='#e2e8ee',linewidth=.8)
        ax.tick_params(length=0,pad=8)
        ax.set_ylabel('AP50:95',labelpad=9,color=gray)
        ax.set_axisbelow(True)
    for k,co,marker in zip(keys,colors,['o','s']):
        y=[float(a[k+'_'+i,'external']['mean']) for i in ['12','24','48','96','0']]
        p.plot(range(5),y,color=co,marker=marker,lw=2.3,ms=6)
        for j in [1,4]:
            p.text(j,y[j]+.32,f'{y[j]:.2f}',color=co,weight='bold',ha='center',fontsize=10)
    p.set_xticks(range(5),['1/12','1/24','1/48','1/96','浮点'],fontproperties=font)
    p.set_xlim(-.25,4.34)
    p.set_ylim(12.8,23.2);p.set_yticks([14,16,18,20,22])
    for h,(k,co) in enumerate(zip(keys,colors)):
        for j,pair in enumerate(['FF','QF','FQ','QQ']):
            v=b[k,pair]
            z=[float(v['s'+str(i)]) for i in seeds]
            m=np.mean(z);x=j+(h-.5)*.33
            q.scatter(x+np.linspace(-.065,.065,5),z,s=14,color=co,alpha=.35,edgecolor='none')
            q.plot([x-.097,x+.097],[m,m],color=co,lw=3)
            q.text(x,24.3-.9*h,f'{m:.2f}',color=co,weight='bold',ha='center',fontsize=9)
    q.set_xticks(range(4),['两者浮点','仅像素取整','仅分母取整','两者取整'],fontproperties=font)
    q.set_ylim(15.6,25);q.set_yticks([16,18,20,22,24]);q.set_xlim(-.45,3.45)
    fig.text(.06,.107,'图 A 的 1/24 为原流程。图 B 固定步长为 1/24，取整分母来自先取整、再插值的图像。短线为均值，圆点为各种子。',fontproperties=font,fontsize=10,color=gray)
    fig.text(.06,.054,'两图均始终校正输入，禁用亮度开关。所有结果用于开发分析，模型精修的是水平框。',fontproperties=font,fontsize=10,color=gray)
    fig.savefig(here/'quantization.png',dpi=165)
if __name__=='__main__':draw()
