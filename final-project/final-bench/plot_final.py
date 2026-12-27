from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,'figure.facecolor':'#F7F9FC','axes.facecolor':'#F7F9FC','savefig.facecolor':'#F7F9FC','text.color':'#182638','axes.labelcolor':'#182638','xtick.color':'#46566B','ytick.color':'#46566B'})
base=Path(__file__).parent
s=pd.read_csv(base/'summary-final.csv')
d=pd.read_csv(base/'single-final.csv')
names=['Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus','ecnu-max']
labels=['Qwen3.5-4B','Gemma 3 4B','Qwen4','DeepSeek Flash']
colors=['#2563EB','#7299D1','#D97706','#059669']
kinds=['arc','picture','poem','riddle','math','code','cast','object']
cn=['ARC','看图猜词','诗经','脑筋急转弯','图形数学','Python 代码','九宫格','猜物首猜']
def matrix(frame,col):
    return frame.pivot(index='kind',columns='model',values=col).reindex(index=kinds,columns=names).to_numpy()
def save(fig,name):
    fig.savefig(base/name,dpi=180,bbox_inches='tight',pad_inches=.25)
    plt.close(fig)
def tidy(ax):
    for k in ('top','right','left'):ax.spines[k].set_visible(False)
    ax.spines['bottom'].set_color('#CAD4E1')
    ax.tick_params(length=0)
    ax.grid(axis='x',color='#DDE5EF',alpha=.8)
    ax.set_axisbelow(True)
def heatmap(ax, values, cols, rows, cmap, vmax=None, fmt=lambda v:f'{v:.1f}', threshold=None):
    vmin=0
    im=ax.imshow(values,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_xticks(np.arange(len(cols)),cols)
    ax.set_yticks(np.arange(len(rows)),rows)
    ax.tick_params(length=0,pad=10)
    for i,row in enumerate(values):
        for j,v in enumerate(row):
            if np.isnan(v):continue
            color='white' if threshold is not None and v>=threshold else '#172B46'
            ax.text(j,i,fmt(v),ha='center',va='center',color=color,fontsize=11,fontweight='bold')
    for spine in ax.spines.values():spine.set_visible(False)
    ax.set_xticks(np.arange(-.5,len(cols),1),minor=True)
    ax.set_yticks(np.arange(-.5,len(rows),1),minor=True)
    ax.grid(which='minor',color='#F7F9FC',linewidth=2)
    ax.tick_params(which='minor',bottom=False,left=False)
    return im
fig=plt.figure(figsize=(10,8.6),layout='constrained')
gs=fig.add_gridspec(2,1,height_ratios=[1.05,2.8])
ax=fig.add_subplot(gs[0])
all7=s[s.kind=='ALL7'].set_index('model').loc[names]
bars=ax.barh(labels,all7.reviewed_accuracy_pct,color=colors,height=.57,zorder=3)
ax.invert_yaxis();ax.set_xlim(0,100);tidy(ax)
ax.xaxis.set_major_formatter(PercentFormatter(100))
ax.bar_label(bars,labels=[f'{v:.2f}%' for v in all7.reviewed_accuracy_pct],padding=6,fontweight='bold')
ax.set_title('七类直接作答 · 平均正确率',loc='left',fontsize=14,fontweight='bold',pad=10)
ax=fig.add_subplot(gs[1])
heatmap(ax,matrix(s,'reviewed_accuracy_pct'),labels,cn,LinearSegmentedColormap.from_list('acc',['#EAF0F8','#9DC8D8','#076B71']),100,lambda v:f'{v:.1f}%',62)
ax.set_title('各题型正确率',loc='left',fontsize=14,fontweight='bold',pad=14)
fig.suptitle('LMFS 竞技场 · 模型能力 Benchmark',fontsize=21,fontweight='bold')
fig.text(.5,-.025,'52 套 × 16 题 · 每类 104 题 · ARC 强化 JSON 提示 · 语义复核口径 · 猜物首猜不计入七类平均',ha='center',color='#587087',fontsize=10)
save(fig,'benchmark-final-accuracy.png')
fig,ax=plt.subplots(figsize=(10,6.8),layout='constrained')
v=matrix(d,'mean_s')
heatmap(ax,v,labels,cn,LinearSegmentedColormap.from_list('lat',['#ECF5FB','#F5C28A','#B54736']),25,lambda a:f'{a:.2f}s',14)
for i,k in enumerate(kinds):
    limit=30 if k=='code' else 10
    for j,t in enumerate(v[i]):
        if t>limit:
            ax.add_patch(plt.Rectangle((j-.47,i-.47),.94,.94,fill=False,edgecolor='#A82121',lw=2.3))
fig.suptitle('单题端到端响应时间',fontsize=21,fontweight='bold')
fig.text(.5,-.04,'第 01 套每类抽测 2 题；基座 batch=1 · 红框表示平均延迟超过普通题 10s / 代码题 30s',ha='center',fontsize=10,color='#587087')
save(fig,'benchmark-final-latency.png')
fig,axes=plt.subplots(2,1,figsize=(10,7.2),layout='constrained')
ax=axes[0]
v=all7.tokens_per_request_second.to_numpy()
bars=ax.barh(labels,v,color=colors,height=.55,zorder=3);ax.invert_yaxis();tidy(ax);ax.set_xlim(0,max(v)*1.25);ax.bar_label(bars,labels=[f'{a:.2f} tok/s' for a in v],padding=5,fontweight='bold')
ax.set_title('有效输出速度 · 七类直接作答',loc='left',fontweight='bold',fontsize=14)
ax=axes[1];x=np.arange(2);w=.3
alloc=all7.peak_GiB.to_numpy()[:2];res=all7.reserved_GiB.to_numpy()[:2]
b1=ax.barh(x-w/2,alloc,height=w,color='#2563EB',label='已分配峰值');b2=ax.barh(x+w/2,res,height=w,color='#9AB6E9',label='保留峰值（含缓存）')
ax.set_yticks(x,labels[:2]);ax.invert_yaxis();tidy(ax);ax.set_xlim(0,35);ax.axvline(32,color='#A82121',linestyle='--',linewidth=1.2,label='32 GiB 标称容量');ax.bar_label(b1,labels=[f'{a:.2f} GiB' for a in alloc],padding=5,fontsize=10);ax.bar_label(b2,labels=[f'{a:.2f} GiB' for a in res],padding=5,fontsize=10);ax.legend(loc='lower right',frameon=False,fontsize=10)
ax.set_title('RTX 5090 · 全量 batch=8 峰值显存',loc='left',fontweight='bold',fontsize=14)
fig.suptitle('推理效率与显存占用',fontsize=21,fontweight='bold')
fig.text(.5,-.035,'输出速度含等待、预处理和解码，分词器有差异；本地基座 batch=8，API 单请求。API 显存暂无数据。',ha='center',fontsize=10,color='#587087')
save(fig,'benchmark-final-efficiency.png')

