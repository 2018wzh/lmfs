from run import *
from eval import eval_dev as ev
import hashlib,math
assert hashlib.sha256(Path(ev.__file__).read_bytes()).hexdigest()=='d0bca34973ce8da67ef76c6cb2e9e1e1bf536cea7f097d1f9d3084c747a9e652'
q=dict(cards())
rows=[json.loads(l) for l in Path('checkpoint.jsonl').read_text(encoding='utf8').splitlines()]
assert len(set(r['id'] for r in rows))==len(rows)
pool=ev.SandboxPool()
try:
 for r in rows:
  c=q[r['id']]
  assert r['kind']==c['kind']
  r['grade'],r['reason']=ev.grade(c,r['answer'],pool)
finally:pool.close()
print(len(rows),collections.Counter(r['reason'] for r in rows))
if len(rows)!=392:sys.exit()
Path('graded.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
kinds='ARC Picture Poem Riddle Math Code Cast'.split()
def counts(g):return [sum(r['kind']==k.lower() and r['grade']==g for r in rows) for k in kinds]
def total(a):return sum(x*y for x,y in zip(a,[20]*5+[30]*2))/56
def fmt(a):return '|'.join(f'{x:g}' for x in a)
def model(name,a):
 t=total(a)
 return f'|{name}|{fmt(a)}|{t:.2f}|{t/1.6:.2f}%|'
a=counts('correct');b=counts('review');t=total(a)
d=sorted(r['seconds'] for r in rows)
s=collections.Counter(r['status'] for r in rows)
assert len(set(r['thread'] for r in rows if r['status']=='ok'))==s['ok']
lines=['# W83 · Official Dev 28 · gpt-6.3-astra (low)',
f'严格正确 {sum(a)}/392，加权 **{t:.4f}/160（{t/1.6:.2f}%）**，较 V10 Final {t-104.375:+.2f} 分。NEEDS_REVIEW 不得分。',
'','每科 56 题。前五科各 20 分，Code 和 Cast 各 30 分。V10、V9 为两轮均值。',
'','|模型或指标|ARC|Picture|Poem|Riddle|Math|Code|Cast|分数 /160|得分率|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
model('V10 Final 4B',[13,45,51,30,32.5,48.5,32]),
model('V9 Clean 4B',[14,45,52,30,30,49.5,32]),
'|DeepSeek V4.1 Flash|—|—|—|—|—|—|—|113.37 / 116.25|70.86% / 72.66%|',
model('Qwen4-35B-A3B strict',[22,52,37,30,52,13,37]),
model('Qwen4-35B-A3B clean',[28,53,37,30,53,49,37]),
model('gpt-6.3-astra (low)',a),
'|Astra 正确率|'+'|'.join(f'{x/56:.2%}' for x in a)+'|—|—|',
f'|Astra NEEDS_REVIEW|{fmt(b)}|—|—|','',
f'- CLI 端到端延迟（含启动，最近秩）P50 {d[195]:.2f} s，P95 {d[372]:.2f} s。并发上限 8，单题 45 s。',
f'- 空答 {s["empty"]}，超时 {s["timeout"]}，其他错误 {s["error"]}，工具事件剔除 {s["tool_rejected"]}。各类互斥，均计零分。',
'- contracts/split_manifest.json 的 dev 28 库逐库校验 SHA-256。排除 Object，calib_requests=0，locked_holdout_requests=0，Blind16=0。',
'- Codex CLI 独立临时会话，仅传原题及随题图片。CLI 自带系统上下文。去首尾空白后用 runtime_v10/eval/eval_dev.py 的 ev.grade 与 SandboxPool 判分。',
'- [W82](v10_w82_final_acceptance.md) · [W68](v9_w68_clean_compliant.md) · [Qwen 汇总](../../reports/qwen4_35b_probe/qwen4_35b_dev28_full7_summary.json)。DeepSeek 两值由任务提供，未核实分科与评分口径。',
'- [逐题结果](w83_astra_dev28/graded.jsonl) · [原始检查点](w83_astra_dev28/checkpoint.jsonl) · [调用脚本](w83_astra_dev28/run.py) · [评分脚本](w83_astra_dev28/grade.py)']
assert len(lines)<=35
Path('../v10_w83_astra_dev28.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines[7:15]))
