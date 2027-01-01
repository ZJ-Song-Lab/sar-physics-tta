"""Assemble the Chinese review atlas without rasterizing the PDF figures."""
from pathlib import Path
import pymupdf as f
import json, re, os, hashlib
from collections import Counter
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'papers'/'figures_journal'
CAT=json.loads((OUT/'catalog.json').read_text(encoding='utf8'))
font=Path(os.getenv('WINDIR','C:/Windows'))/'Fonts'
notes=[
'三路均取 q = 0，z 从上至下为 -0.8、0、0.8。25 个视图共用下方的冻结网络，橙色输出框为坐标均值。',
'白色虚线标出两倍采样窗。64 个场景块中有 60 个参与参考估计。右侧是入选块的幅度频数。局部背景取自切片外侧 5 个像素宽的环带。',
'中心视图按极化分别计算增益。下排依次显示平移后的对数幅度、局部差值、最小与最大响应以及两个极化通道的有界响应。',
'两套 DSSDD 候选框共用 380 幅图像和 1,203 个标注。每套候选流都输入 VV 和 VH。先在同一种子内平均两套候选流的 AP，再对五个种子取均值。',
'仅对得分不低于 0.05 的候选框执行精修。其余正得分候选保留原坐标参与计分。入选计数包含不同种子和候选流对同一场景的重复观测。',
'选取种子 3407 的 VV 候选流中得分最高的框。前两行共用 0 至 8 的对数幅度显示范围，末行背景固定，橙色框为各视图的独立预测。',
'上排为各层通道响应的均方根，按各层最大值归一化。下排四张矩阵共用对称色阶，每张保留一个空间轴和投影后的 16 个通道。',
'虚线对应零偏移。视图中重复的偏移点在曲线上重合，计算均值时仍按出现次数加权。右图的青绿框为中心视图输出，橙色框为坐标均值。',
'每条线段连接同一规则在两种 DSSDD 候选条件下的得分。连续增益对照按环带统计量有条件地校正输入，主方法按场景参考校正所有入选框。',
'每个点是 25 视图均值相对中心视图的平均变化。误差线为五个种子配对变化的样本标准差。竖线表示两种推理规则得分相同。',
'横向线段从零延伸至对应种子的配对变化。两种 DSSDD 候选条件的平均变化均为正，部分种子上的变化为负。',
'圆点和三角形区分两套候选流。每组保留十个观测值。箱体覆盖四分位距，中线为中位数，须线延伸至 1.5 倍四分位距内的最远观测值。',
'横轴为按类别排列的四组配置，各面板纵轴范围不同。新增集、盲测集分别在 3 个和 1 个视图时得分最高，两种 DSSDD 候选条件均在 25 个视图时最高。',
'右图将左图相邻配置的 AP50:95 变化分别除以新增的 2、6、16 次前向计算。计量单位是每增加一次前向计算带来的分数变化。',
'25 次计算涵盖 13 种不同的对数偏移，零偏移占 3/25，两个极端偏移各占 1/25。右图按前向计算次数划分，未测量硬件运行时间。',
'分别切换切片和环带的像素来源，按相应来源重新估计分母。原候选条件下，第一组检查点的交互差为 0.548 个 AP50:95 点，重缩放条件下为 0.835 点。',
'两种残差头均以场景参考的中心视图为基准。边界残差在原候选条件下提高 AP50，降低 AP75。三个指标共同呈现定位变化。',
'左图仅当 VV 和 VH 的环带对数幅度中位数均低于 ln 2 时校正。右图对全部入选框校正。浅灰行表示不额外取整，数值为 AP50:95。',
'圆点和横线分别表示五个种子的 AP50:95 均值与样本标准差。四列横轴范围不同。因子、耦合和格点三组按各自的训练目标比较。',
'服务器原始日志共 50 轮，曲线未平滑。验证目录中的 232 幅图像均可在训练目录中找到，本组仅检查训练与评估流程。',
'左图取自服务器记录，中图和右图来自同一检查点的本机重放。46 幅图像均出现在训练和验证目录，不能用来估计独立泛化性能。',
'上排是标注多边形的水平外接框，下排为置信度不低于 0.25 的重放预测。四幅图的标注数依次为 1、7、5、10，展示的预测数为 1、7、3、7。']
assert len(notes)==len(CAT)==22
def text(page,x,y,s,style='body',size=10,color=(0,0,0)):
    name={'body':'simsun.ttc','head':'simhei.ttf','latin':'times.ttf','bold':'timesbd.ttf'}[style]
    page.insert_text((x,y),s,fontname=style,fontfile=str(font/name),fontsize=size,color=color)
def caption(page,y,s):
    face=f.Font(fontfile=str(font/'simsun.ttc'))
    line=''
    count=0
    for ch in s:
        if face.text_length(line+ch,fontsize=9)>482 and ch not in '。，）':
            text(page,27,y,line,size=9)
            y+=13; count+=1;line=''
        line+=ch
    text(page,27,y,line,size=9)
    assert count<=1,s
def run():
    doc=f.open();toc=[]
    for i in range(0,22,2):
        p=doc.new_page(width=545.04,height=704)
        text(p,27,23,'SAR   /   ', 'bold',10,(.13,.30,.45))
        text(p,65,23,'舰船候选框精修研究图集','head')
        text(p,474,23,f'{i//2+1:02}   /   11','latin')
        p.draw_line((27,32),(518,32),color=(.65,.73,.80),width=.65)
        pages=[f.open(OUT/'zh'/(item['stem']+'.pdf')) for item in CAT[i:i+2]]
        heights=[d[0].rect.height for d in pages]
        gap=(660-sum(heights)-2*62)/4
        assert gap>=0
        y=43
        for k,d in enumerate(pages):
            num=i+k
            title=CAT[num]['title']
            toc.append([1,f'{num+1:02}  {title}',i//2+1,y])
            text(p,27,y+10,f'{num+1:02}','bold',10,(.04,.46,.43))
            text(p,47,y+10,title,'head')
            y+=22+gap
            p.show_pdf_page(f.Rect(27,y,518.04,y+heights[k]),d,0)
            y+=heights[k]+gap+13
            caption(p,y,notes[num])
            y+=27
            if k==0:p.draw_line((27,y-6),(518,y-6),color=(.83,.87,.89),width=.5)
        assert y<705
    doc.set_toc(toc)
    doc.set_metadata({'title':'SAR 舰船候选框精修 | 中英文论文插图对照用中文图集'})
    doc.subset_fonts()
    doc.save(OUT/'SAR_figure_atlas_ZH.pdf',garbage=4,deflate=True)
    doc.close()
    for row,n in zip(CAT,notes): row['note']=n
    (OUT/'figure_index.json').write_text(json.dumps(CAT,indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':run()
