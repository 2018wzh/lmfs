from factory18 import *
from w4gate import S
out=S/'w41'
def save(name,a):
 p=out/name
 for x in a:x['bank52_leakage_hits']=0
 p.write_bytes(''.join(dump(x)+'\n' for x in a).encode())
 b=check_file_leakage(name,list(rows(p)),idx)
 print(name,len(a),b['bank52_leakage_hits'],sha(p.read_bytes()))
 assert not b['bank52_leakage_hits']
if __name__=='__main__':
 d={}
 for p,t in itertools.chain(((r['input']['prompt'],r['final']) for r in refs('riddle')),((r['prompt'],r['target']) for r in rows(S/'w18_night/riddle.jsonl'))):
  q=p.replace('只输出最简答案。','').strip()
  if len(t)<=8 and len(q)<145 and safe('riddle',p,t) and safe('riddle',q,t):
   d.setdefault(q,set()).add(t)
 a=[row('riddle','train',q,next(iter(ts))) for q,ts in d.items() if len(ts)==1]
 random.Random(41).shuffle(a)
 save('seed.jsonl',a)
