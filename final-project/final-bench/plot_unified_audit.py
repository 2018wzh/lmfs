from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'figure.facecolor':'#F7F9FC','axes.facecolor':'#F7F9FC','savefig.facecolor':'#F7F9FC','text.color':'#182638'})
models=['Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus','ecnu-max']
labels=['Qwen3.5-4B','Gemma 3 4B','Qwen4','DeepSeek Flash']
kinds=['picture','poem','riddle','math','code','cast','object']
cn=['看图猜词','诗经','脑筋急转弯','图形数学','Python 代码','九宫格','猜物首猜']
old=pd.read_csv('format-audit.csv',keep_default_na=False)
new=pd.read_csv('format-audit-unified.csv',keep_default_na=False)
def counts(d,pred):
    return d[pred(d)].groupby(['kind','model']).size().unstack(fill_value=0).reindex(index=kinds,columns=models,fill_value=0).fillna(0).to_numpy()
fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
for i,(title,condition) in enumerate([
    ('空输出',lambda d:d.wrapper=='empty_output'),
    ('格式可恢复（离线诊断）',lambda d:d.recovered.astype(str).str.lower()=='true')]):
    l,r=counts(old,condition),counts(new,condition)
    vmax=max(1,l.max(),r.max())
    for j,(data,caption) in enumerate([(l,'上轮'),(r,'统一强化后')]):
        ax=axes[i,j]
        ax.imshow(data,aspect='auto',cmap=LinearSegmentedColormap.from_list('audit',['#EDF3FA','#E2B37F','#A23B32']),vmin=0,vmax=vmax)
        ax.set_xticks(np.arange(4),labels,rotation=0)
        ax.set_yticks(np.arange(7),cn)
        ax.set_title(f'{title} · {caption}',loc='left',fontweight='bold')
        ax.tick_params(length=0,pad=8,labelsize=9)
        for row,col in np.ndindex(data.shape):
            ax.text(col,row,int(data[row,col]),ha='center',va='center',fontweight='bold',color='white' if data[row,col]>.65*vmax else '#172B46')
        for spine in ax.spines.values():spine.set_visible(False)
fig.suptitle('其他题型 · 格式失分修正前后对照',fontweight='bold',fontsize=20)
fig.text(.5,-.025,'每类 104 道；格式可恢复仅供诊断，包含参考诗文辅助提取，未直接计入主评分。',ha='center',color='#587087',fontsize=10)
fig.savefig('benchmark-unified-format-audit.png',dpi=180,bbox_inches='tight',pad_inches=.25)
