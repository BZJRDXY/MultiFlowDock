"""Read only the paired output tables, not candidate selection scores."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.patches import Patch
import csv
fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
matplotlib.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
D=Path(__file__).resolve().parent
a=list(csv.DictReader((D/'systems.csv').open(encoding='utf-8-sig')))
names=['5E13','8DCV','5LPB','4B1L']
fig,axs=plt.subplots(2,2,figsize=(12,7.7),dpi=140)
fig.subplots_adjust(top=.79,bottom=.12,left=.07,right=.97,hspace=.46,wspace=.24)
colors=['#677e99','#007c76'];ink='#163951'
fig.text(.064,.924,'优化路径后，四个体系的穿插积分都下降，终态收益不一致',fontsize=17,weight='bold',color=ink)
fig.legend(handles=[Patch(color=c,label=t)for c,t in zip(colors,('A   直达路径','G   优化路径'))],ncol=2,frameon=False,loc='upper left',bbox_to_anchor=(.06,.9),fontsize=11)
for ax,(key,label,fmt) in zip(axs.flat,[('joint_arc_integral','界面穿插积分   Å²  ↓','.1f'),('joint','定位且通过 PB   每体系 10 条  ↑','.0f'),('ca_severity_new','新增连接角异常严重度  ↓','.1f'),('f1','原生相互作用 PLIF F1  ↑','.3f')]):
    top=0.
    for j,arm in enumerate('AG'):
        x=[v+(.19 if j else -.19) for v in range(4)]
        y=[float(next(t[key] for t in a if t['pdb']==p and t['arm']==arm))for p in names]
        top=max(top,max(y));bars=ax.bar(x,y,width=.35,color=colors[j],zorder=3)
        ax.bar_label(bars,labels=[format(v,fmt) for v in y],padding=3,fontsize=9,color=ink)
    ax.set_ylim(0,top*1.21);ax.set_xticks(range(4),names)
    ax.set_title(label,loc='left',color=ink,weight='bold',fontsize=12)
    ax.grid(axis='y',color='#E1E9ED',lw=.7,zorder=0);ax.spines[['top','left','right']].set_visible(False)
    ax.spines['bottom'].set_color('#BDCCDA');ax.tick_params(length=0,pad=5,colors='#415A70')
fig.text(.067,.044,'相同父权重、物理终点、解码器、采时和训练预算。每体系 10 个配对新起点，模型均自主生成 20 步。',color='#476478',fontsize=10)
fig.savefig(D/'A_G.png',facecolor='white')
