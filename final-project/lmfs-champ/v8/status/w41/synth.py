from cast_kl import ask
import json,re,concurrent.futures as cf
def solve(x):
 assert x['bank52_leakage_hits']==0
 try:
  s=ask('根据谜面及已核验的谜底，写一句具体拆字、谐音、推理或反转依据，尽量8到12字，不超过18字。仅输出<clue>依据</clue>再换行原样写谜底。\n'+x['prompt']+'\n谜底：'+x['target'],65)['message']['content'].strip()
  m=re.fullmatch(r'<clue>([^<>\n]{3,18})</clue>\n([^\n]+)',s)
  if m and m[2]==x['target']:return [x['prompt'],s]
 except Exception as e: print(type(e).__name__,flush=True)
with cf.ThreadPoolExecutor(4) as pool,open('responses.txt','w') as f:
 for y in pool.map(solve,map(json.loads,open('seed.jsonl'))):
  if y: print(json.dumps(y,ensure_ascii=False),file=f,flush=True)
