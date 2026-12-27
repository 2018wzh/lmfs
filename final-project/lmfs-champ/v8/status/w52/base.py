import sys,os,random,re,json,unicodedata,math,ast,itertools
from collections import Counter,defaultdict
from pathlib import Path
V=Path(__file__).resolve().parents[2]
os.chdir(V)
sys.path.insert(0,str(V/'scripts'))
from factory18 import row,pp,sb,rows,refs,sha,dump,safe,audit,idx,check_file_leakage
from w4gate import T
D=V/'data_v9_strong'
def export(name,l):
    random.Random(52).shuffle(l)
    f=D/('v9_strong_'+name+'.jsonl')
    assert len(l)==len(set(x['prompt'] for x in l))
    assert all(safe(x['kind'],x['prompt'],x['target']) for x in l)
    assert check_file_leakage(f.name,l,idx)['bank52_leakage_hits']==0
    for x in l:x['bank52_leakage_hits']=0
    D.mkdir(exist_ok=True)
    f.write_bytes(''.join(dump(x)+'\n' for x in l).encode())
    print(name,len(l),Counter(x['meta']['source'] for x in l),audit(f)['bank52_leakage_hits'],sha(f.read_bytes()),flush=True)

