from factory18 import V,pp,row,sha,safe,idx,check_file_leakage,dump
from pathlib import Path
import datetime,json,re,unicodedata,collections
out=V/'status'/('w28_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
out.mkdir()
print(out)
def snapshot(p):
    with (V/'status'/p).open('rb') as f:
        data=f.read()
    if not data.endswith(b'\n'):
        try:json.loads(data.splitlines()[-1])
        except (ValueError,IndexError):data=data[:data.rfind(b'\n')+1]
    (out/Path(p).name).write_bytes(data)
    return list(map(json.loads,data.splitlines()))
night=snapshot('w18_night/riddle.jsonl')
cand=[r for r in snapshot('ecnu_candidates.jsonl') if r['kind']=='riddle' and r['answer']==r['expected'] and r['verification']=='answer_match_explanation_pending']
print(len(night),len(cand))
suffix='\n只输出最简答案。'
pool={}
for r in night+cand:
    p=r['prompt'].split('\n忽略原题输出格式。')[0].strip()
    q=p.removeprefix('[RIDDLE]').strip().removesuffix(suffix).removesuffix('答案：').strip()
    t=r.get('target',r.get('answer'))
    if not isinstance(t,str):continue
    t=t.strip()
    if not 1<=len(t)<=12 or not 5<=len(q)<=120 or t in q or re.search(r'[\r\n\[\]]',q+t) or re.search(r'[，。；：！？、,;:!?\s（）()]',t):continue
    p=pp.build_riddle_prompt(q)+suffix
    if not safe('riddle',q,t) or not safe('riddle',p,t):continue
    key=re.sub(r'[^\w]','',unicodedata.normalize('NFKC',q)).casefold()
    if key:pool.setdefault(key,{}).setdefault(t,row('riddle','synthetic' if 'target' in r else 'matched',p,t))
rows=[next(iter(v.values())) for v in pool.values() if len(v)==1]
for r in rows:
    assert r['prompt'].startswith('[RIDDLE]\n') and r['prompt'].endswith(suffix)
    r.update(id='w28_'+sha(r['prompt'].encode())[:24],image='')
name='riddle_ecnu_v2.jsonl'
assert rows and len({r['id'] for r in rows})==len(rows)
audit=check_file_leakage(name,rows,idx)
print(audit)
assert audit['bank52_leakage_hits']==0
for r in rows:r['bank52_leakage_hits']=0
b=''.join(dump(r)+'\n' for r in rows).encode()
assert check_file_leakage(name,list(map(json.loads,b.splitlines())),idx)['bank52_leakage_hits']==0
(out/name).write_bytes(b)
print(len(rows),sha(b))
