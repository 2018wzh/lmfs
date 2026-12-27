from source import *
from eval import eval_dev as ev
import hashlib
assert hashlib.sha256(Path(ev.__file__).read_bytes()).hexdigest()=='d0bca34973ce8da67ef76c6cb2e9e1e1bf536cea7f097d1f9d3084c747a9e652'
sys.path.append(str(Path('../../../../lmfs-champ/reports/qwen4_35b_probe').resolve()))
import grade_and_compare as text,grade_vision_and_merge as vision
def read(p):return list(map(json.loads,Path(p).read_text('utf8').splitlines()))
def clean(i,a):
 c=q[i];k=c['kind']
 return text.extract_clean(k,a) if k in text.TARGET_KINDS else vision.extract_clean(k,a,c['prompt'])
ref={x['id']:x for x in read('../w91_paired_diff/q4_uncensored_vs_ecnu_plus_392.jsonl')}
assert set(ref)==set(q)
print('clean differences',Counter(x['kind'] for i,x in ref.items() if clean(i,x['bf'])!=x['bc']))
names=['ecnu-max-on','ecnu-plus-low','ecnu-plus-high']
def grade(name):
 off=name.endswith('-off')
 rows=read('../w89_ecnu_dev28/'+name[:-4]+'.graded.jsonl' if off else name+'.jsonl')
 assert len(rows)==392 and {r['id'] for r in rows}==set(q)
 pool=ev.SandboxPool()
 try:
  for r in rows:
   i=r['id'];c=q[i];a=r['answer'];b=clean(i,a)
   assert c['kind']==r['kind']
   if not off:r['grade'],r['reason']=ev.grade(c,a,pool)
   r['clean']=b
   r['clean_grade'],r['clean_reason']=ev.grade(c,b,pool) if b!=a else (r['grade'],r['reason'])
 finally:pool.close()
 print(name,Counter(r['grade'] for r in rows),Counter(r['clean_grade'] for r in rows))
 if name=='ecnu-plus-off':print('grade differences',Counter(r['kind'] for r in rows if r['clean_grade']!=ref[r['id']]['bcg']))
 Path(name+'.graded.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),'utf8')
if __name__=='__main__':
 for n in sys.argv[1:]:grade(n)
