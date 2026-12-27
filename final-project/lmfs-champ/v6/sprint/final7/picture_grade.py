"""Stringent exact match, with only whitespace/quotation stripping. No alias mining."""
from pathlib import Path
import hashlib,json,sys,re,statistics,itertools
D=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return list(map(json.loads,p.read_bytes().splitlines()))
def clean(s):return s.strip(' \n\r\t「」『』“”‘’"《》。') if isinstance(s,str)else ''
def eval_answer(o,mode):
    if o.get('finish')!='stop':return '',False
    t=o['answer']
    if mode=='evidence':
        wrapped=re.fullmatch(r'\x60{3}(?:json)?\s*\n(.+?)\n\x60{3}',t,re.S|re.I)
        try:r=json.loads(wrapped[1]if wrapped else t)
        except (ValueError,RecursionError):return '',False
        if type(r)is not dict or set(r)!={'answer','visible','relation'}:return '',False
        return clean(r['answer']),bool(r['visible'] and r['relation'])
    return clean(t),False
def grade(names):
    refs=D/'picture_refs.jsonl';tfile=D/'picture_teacher.jsonl'
    assert digest(refs)=='d699ba64edb3052c7d14d5b3d331a75a3701e7073e63ca3a3f102e4695a5085f'
    assert digest(tfile)=='23124fb8a8cd83df6c7a2fc0a7896957db6ef5f40c5b48fc5067827b4969455b'
    ref={r['id']:r for r in load(refs)}
    data={}
    def add(key,o,mode,src):
        uid=o['id'];t=ref[uid]
        assert t['split']=='train'and t['sha']==o['sha']
        pred,relation=eval_answer(src,mode)
        hit=bool(pred)and pred==clean(t['reference'])
        pool=data.setdefault(key,{})
        assert uid not in pool
        pool[uid]=dict(hit=hit,answered=bool(pred),length=src.get('finish')=='length',tokens=src.get('tokens',0),relation=relation)
    for o in load(tfile):add('q4_'+o['arm'],o,o['arm'],o)
    file_hash={'q4':digest(tfile)}
    for name in names:
        f=D/(name+'.jsonl')
        file_hash[name]=digest(f)
        for o in load(f):
            for mode,src in o['views'].items():add(name+'_'+mode,o,mode,src)
    def stats(pool,keys):
        rows=[pool[k]for k in keys if k in pool]
        return dict(n=len(rows),answered=sum(t['answered']for t in rows),exact=sum(t['hit']for t in rows),
                    cut=sum(t['length']for t in rows),mean_tokens=round(statistics.mean(t['tokens']for t in rows),2)if rows else None,
                    paired_evidence=sum(t['relation']and t['hit']for t in rows))
    cohorts={'all':list(ref),'outside_named_pools':[k for k,r in ref.items() if not r['seen']]}
    for src in sorted({r['source']for r in ref.values()}):cohorts[src]=[k for k,r in ref.items() if r['source']==src]
    for name,pool in data.items():
        if not name.endswith('_zoom'):assert set(pool)==set(ref)and len(pool)==284
    def comp(a,b,group):
        v=[(a[i]['hit'],b[i]['hit'])for i in group if i in a and i in b]
        return dict(n=len(v),left_only=v.count((True,False)),right_only=v.count((False,True)),both=v.count((True,True)))
    result=dict(scope='Training images, strict single reference. The membership flags only describe the three final-stage pools and cannot certify a holdout. Visible clues are not automatically certified.',hashes=file_hash,
      stats={group:{name:stats(rows,keys)for name,rows in data.items()}for group,keys in cohorts.items()},
      comparisons={group:{a+'__'+b:comp(data[a],data[b],keys)for a,b in itertools.combinations(sorted(data),2)}for group,keys in cohorts.items()})
    print('all',{k:(r['exact'],r['n'])for k,r in result['stats']['all'].items()})
    for g,p in result['comparisons'].items():
        for k,r in p.items():
            if k.count('_fast')==2:print(g,k,r)
    stem='pictures_'+('_'.join(names)or 'teacher')
    (D/(stem+'.json')).write_text(json.dumps(result,indent=2))
if __name__=='__main__':grade(sys.argv[1:])
