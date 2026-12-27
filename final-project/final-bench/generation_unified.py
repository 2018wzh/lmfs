from pathlib import Path
import pandas as pd,json
from cases import cases
kinds=['arc','picture','poem','riddle','math','code','cast','object']
labels_cn=['ARC','看图猜词','诗经','脑筋急转弯','图形数学','Python 代码','九宫格','猜物首猜']
names=['Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus','ecnu-max']
labels=['Qwen3.5-4B','Gemma 3 4B','Qwen4','DeepSeek Flash']
limits={t['id']:t['n'] for t,_ in cases()}
rows=[]
for name in names:
    raw=[json.loads(l) for l in Path(name+'-unified.jsonl').read_text(encoding='utf8').splitlines()]
    for r in raw:
        rows.append(dict(model=name,id=r['id'],kind=r['kind'],empty=not r['answer'].strip(),think_prefix=r['answer'].lstrip().startswith('<think>'),capped=r.get('finish')=='length' or (not name.startswith('ecnu') and r['tokens']>=limits[r['id']]),tokens=r['tokens'],limit=limits[r['id']]))
df=pd.DataFrame(rows)
assert len(df)==3328
df.to_csv('generation-unified.csv',index=False,encoding='utf-8-sig')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','figure.facecolor':'#F7F9FC','savefig.facecolor':'#F7F9FC','axes.unicode_minus':False})
fig,axes=plt.subplots(1,2,figsize=(12,6.7),layout='constrained')
for ax,(col,title) in zip(axes,[('capped','触及 token 上限'),('think_prefix','以 <think> 开头')]):
    matrix=df.groupby(['kind','model'])[col].sum().unstack().reindex(index=kinds,columns=names).to_numpy()
    ax.imshow(matrix,aspect='auto',vmin=0,vmax=104,cmap=LinearSegmentedColormap.from_list('heat',['#EDF3FA','#E6AF7C','#AE382F']))
    ax.set_xticks(range(4),labels,rotation=13,ha='right')
    ax.set_yticks(range(8),labels_cn)
    ax.tick_params(length=0,pad=8,labelsize=10)
    for i,j in np.ndindex(matrix.shape):ax.text(j,i,int(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>70 else '#172B46',fontweight='bold')
    ax.set_title(title,loc='left',fontweight='bold',fontsize=14)
    for sp in ax.spines.values():sp.set_visible(False)
fig.suptitle('统一重测 · 输出预算与思维链现象',fontsize=20,fontweight='bold')
fig.text(.5,-.025,'每类 104 道；本地按实际 token 计数检测上限，API 按 finish_reason=length 判断；仅统计可见思维链。',ha='center',fontsize=10,color='#587087')
fig.savefig('benchmark-unified-generation.png',dpi=180,bbox_inches='tight',pad_inches=.25)
