from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'figure.facecolor':'#F7F9FC','axes.facecolor':'#F7F9FC','font.size':11})
models=['Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus','ecnu-max']
labels=['Qwen3.5-4B','Gemma 3 4B','Qwen4','DeepSeek Flash']
raw=pd.read_csv('summary-reviewed.csv')
final=pd.read_csv('summary-final.csv')
old=raw[raw.kind=='arc'].set_index('model').loc[models]
new=final[final.kind=='arc'].set_index('model').loc[models]
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for ax,col,title,unit in zip(axes.flat,['accuracy_pct','p50_s','p95_s','mean_tokens'],['严格正确率','响应延迟 P50','响应延迟 P95','平均输出 Token'],['%','s','s','']):
    y=np.arange(4)
    for off,data,color,label in [(-.18,old,'#9AAEC8','原始提示'),(.18,new,'#047857','强化 JSON 提示')]:
        b=ax.barh(y+off,data[col],height=.32,color=color,label=label)
        ax.bar_label(b,labels=[f'{v:.1f}{unit}' for v in data[col]],padding=3,fontsize=10)
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,max(old[col].max(),new[col].max())*1.25)
    ax.set_title(title,loc='left',fontweight='bold')
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.tick_params(length=0)
    for spine in ax.spines.values():spine.set_visible(False)
fig.legend(*axes[0,0].get_legend_handles_labels(), loc='outside lower center', ncols=2, frameon=False)
fig.suptitle('ARC · 四模型统一强化 JSON 提示消融',fontsize=20,fontweight='bold')
fig.text(.5,-.085,'同一 104 道题、max_tokens=1536、纯文本输入；基座 batch=8，API 单请求。',ha='center',color='#52677C')
fig.savefig('benchmark-final-arc-ablation.png',dpi=180,bbox_inches='tight',pad_inches=.25)
plt.close(fig)
audit=pd.read_csv('format-audit.csv')
kinds=['picture','poem','riddle','math','code','cast','object']
ticks=['看图猜词','诗经','脑筋急转弯','数学','代码','九宫格','猜物首猜']
fig,axes=plt.subplots(1,2,figsize=(12,5.6),layout='constrained')
for ax,condition,title,cmap in [
    (axes[0],(audit.recovered==True)&(~audit.review_result.isin(['correct','accepted_equivalent'])),'已有正确内容但可提取恢复（新增）','Greens'),
    (axes[1],audit.wrapper=='empty_output','空输出','Oranges')]:
    g=audit[condition].groupby(['kind','model']).size().unstack().reindex(index=kinds,columns=models).fillna(0)
    data=g.to_numpy()
    ax.imshow(data,aspect='auto',cmap=cmap,vmin=0,vmax=max(1,data.max()))
    ax.set_xticks(range(4),labels,rotation=24,ha='right');ax.set_yticks(range(7),ticks)
    for i in range(7):
        for j in range(4):
            val=int(data[i,j]);ax.text(j,i,str(val),ha='center',va='center',color='white' if val>data.max()*.6 else '#172B46',fontweight='bold')
    ax.set_title(title,fontsize=12,fontweight='bold')
    ax.tick_params(length=0)
    for spine in ax.spines.values():spine.set_visible(False)
fig.suptitle('其他题型 · 格式失分与空输出审计',fontsize=19,fontweight='bold')
fig.text(.5,-.04,'每格为题数（每类 104 题）；诗经提取使用参考文本比对，仅供离线诊断，未计入主分数。',ha='center',color='#52677C',fontsize=10)
fig.savefig('benchmark-final-format-audit.png',dpi=180,bbox_inches='tight',pad_inches=.25)


