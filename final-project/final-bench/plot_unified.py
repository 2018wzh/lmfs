from pathlib import Path
script = Path('plot_final.py').read_text(encoding='utf-8-sig')
script = script.replace('summary-final.csv','summary-unified.csv').replace('single-final.csv','single-unified.csv')
script = script.replace('benchmark-final-','benchmark-unified-')
script = script.replace('reviewed_accuracy_pct','accuracy_pct').replace('语义复核口径','严格裁判口径')
script = script.replace('ARC 强化 JSON 提示','八类统一强化提示 · 基座移除换行停止词')
script = script.replace('ax.set_xlim(0,35);ax.axvline(32','ax.set_xlim(0,85);ax.axvline(79.65')
script = script.replace('32 GiB 标称容量','H800 79.65 GiB 可见容量')
script = script.replace('RTX 5090 · 全量 batch=8 峰值显存','H800 PCIe · 全量 batch=8 峰值显存')
script = script.replace('有效输出速度','端到端输出速度').replace("ax.legend(loc='lower right',frameon=False,fontsize=10)","ax.legend(loc='center right',bbox_to_anchor=(.82,.5),frameon=False,fontsize=10)")
exec(compile(script,'plot_unified','exec'))
# Accuracy delta is calculated on identical automatic grader results.
old=pd.read_csv(base/'summary-final.csv')
diff=matrix(s,'accuracy_pct')-matrix(old,'accuracy_pct')
fig,ax=plt.subplots(figsize=(10,6.8),layout='constrained')
lim=max(10,np.abs(diff).max())
im=ax.imshow(diff,aspect='auto',cmap='RdBu',vmin=-lim,vmax=lim)
ax.set_xticks(np.arange(4),labels);ax.set_yticks(np.arange(8),cn)
ax.tick_params(length=0,pad=10)
for i in range(8):
    for j in range(4):
        ax.text(j,i,f'{diff[i,j]:+.1f} pp',ha='center',va='center',fontweight='bold',color='white' if abs(diff[i,j])>.65*lim else '#172B46')
fig.colorbar(im,ax=ax,shrink=.82,label='正确率变化（百分点）')
fig.suptitle('统一格式提示与换行停止词修正 · 准确率变化',fontsize=19,fontweight='bold')
fig.text(.5,-.035,'对比上轮 ARC 强化后的严格评分；基座从 RTX 5090 换为 H800；API ARC 沿用相同提示的已有结果。',ha='center',fontsize=10,color='#587087')
save(fig,'benchmark-unified-delta.png')


