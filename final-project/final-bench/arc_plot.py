import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'figure.facecolor':'#F7F9FC','axes.facecolor':'#F7F9FC','font.size':11})
d=pd.read_csv('arc-diagnostic.csv')
groups=[d[d.model==name] for name in ('ecnu-plus','ecnu-plus-arc-constrained')]
metrics=[('严格正确率', [g.strict_correct.mean()*100 for g in groups],'%'),('延迟中位数',[g.seconds.median() for g in groups],'s'),('输出 Token 中位数',[g.tokens.median() for g in groups],' tokens'),('10 秒内正确率',[(g.strict_correct & (g.seconds<=10)).mean()*100 for g in groups],'%')]
fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
for ax,(title,vals,unit) in zip(axes.flat,metrics):
    bars=ax.barh(['原始提示','强化 JSON 约束'],vals,color=['#91A8C5','#059669'],height=.5)
    ax.invert_yaxis();ax.set_xlim(0,max(vals)*1.28)
    ax.bar_label(bars,labels=[f'{v:.0f}{unit}' if unit==' tokens' else f'{v:.2f}{unit}' for v in vals],padding=5,fontweight='bold')
    ax.set_title(title,loc='left',fontweight='bold',fontsize=13)
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for spine in ax.spines.values():spine.set_visible(False)
fig.suptitle('Qwen4 · ARC 输出格式约束的效果',fontsize=20,fontweight='bold')
fig.text(.5,-.025,'同一批 104 道 ARC 题，纯文本输入，max_tokens=1536，温度=0；10 秒内正确率为按请求耗时统计。',ha='center',color='#52677C',fontsize=10)
fig.savefig('arc-prompt-ablation.png',dpi=180,bbox_inches='tight',pad_inches=.2)
