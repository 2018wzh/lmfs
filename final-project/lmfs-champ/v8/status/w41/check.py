from cast_kl import ask
import json,concurrent.futures as cf
def check(x):
 assert x['bank52_leakage_hits']==0
 try:
  s=ask('独立审核中文谜语训练样本。仅当线索能合理解释谜底且没有逻辑矛盾、杜撰、错误拆字或强行谐音时输出Y，否则输出N。仅输出一个字母。\n'+x['prompt'].split('\n用<clue>')[0]+'\n'+x['target'],4)['message']['content'].strip()
  return x['id'],s=='Y'
 except Exception:return x['id'],False
with cf.ThreadPoolExecutor(4) as pool,open('ok.txt','w') as f:
 for key,ok in pool.map(check,map(json.loads,open('riddle_cot_v9.jsonl'))):
  print(key,int(ok),file=f,flush=True)
