"""Controlled ablation of reverse-clause recall; use only hash-pinned V5 training material."""
from pathlib import Path
from collections import Counter
import json, hashlib, random, sys, re

V=Path(__file__).resolve().parent
root=V.parent
sys.path.insert(0,str(root))
from contracts import prompt_protocol as pp

def widths(prompt):
    parts = re.split(r'[^\u3400-\u9fff\U00020000-\U0002a6df＿_]+', '\n'.join(pp.extract_poem_skeleton(prompt).body_lines))
    return [n for part in parts if (n:=sum(c in '＿_' for c in part))]

def flip(text, sizes):
    assert len(text)==sum(sizes)
    at=0
    pieces=[]
    for n in sizes:
        pieces.append(text[at:at+n])
        at+=n
    return ''.join(reversed(pieces))

def backward(prompt):
    old='请按原序输出缺失汉字'
    assert prompt.count(old)==1
    return prompt.replace(old,'请从最后一个缺句向前逐句补全，句内保持正序，连写缺失汉字')

def restore(text, prompt):
    return flip(pp.strip_non_cjk(text),widths(prompt)[::-1])

def transform(r):
    sk=pp.extract_poem_skeleton(r['prompt'])
    assert sk.has_prefix_blanks and not sk.has_suffix_blanks
    sizes=widths(r['prompt'])
    target=flip(r['target'],sizes)
    assert restore(target,r['prompt'])==r['target']
    return dict(r,id='back_'+r['id'],prompt=backward(r['prompt']),target=target,
                meta=dict(r['meta'],mode='backward_clauses',origin_id=r['id']))

def generate():
    src=root/'v5/evidence/b4/train.jsonl'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='f8e17a24beb3d9bf6c817804d424a91be549ccaa4c8709c28f9b06e6467deadd'
    rows=list(map(json.loads,src.read_text('utf8').splitlines()))
    assert len(rows)==3200 and all(r['meta']['split']=='train' for r in rows)
    rng=random.Random(621224)
    rng.shuffle(rows)
    pre,post,recall,other=[],[],[],[]
    for r in rows:
        if r['kind']!='poem':other.append(r)
        elif r['meta']['mode']=='recall':recall.append(r)
        elif pp.extract_poem_skeleton(r['prompt']).has_prefix_blanks:pre.append(r)
        else: post.append(r)
    assert [len(x) for x in (pre,post,recall,other)]==[1173,1197,180,650]
    groups={}
    for r in recall:
        groups.setdefault(r['meta']['group_id'],r)
    assert len(groups)==160
    pairs=[(r,transform(r)) for r in pre]
    pairs+=[(r,r) for r in post[:417]+list(groups.values())+other]
    rng.shuffle(pairs)
    assert len(pairs)==2400
    for j,tag in enumerate(['p0','p1']):
        dest=V/'pools'/tag;dest.mkdir(parents=True,exist_ok=True)
        batch=[p[j] for p in pairs]
        assert len({r['id'] for r in batch})==2400
        binary=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in batch).encode('utf8')
        out=dest/'train.jsonl'
        if out.exists() and out.read_bytes()!=binary: raise FileExistsError(out)
        out.write_bytes(binary)
        meta=dict(tag=tag,count=len(batch),sha256=hashlib.sha256(binary).hexdigest(),
            input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
            kinds=Counter(r['kind'] for r in batch),modes=Counter(r['meta'].get('mode') for r in batch if r['kind']=='poem'),
            changed_targets=sum(x['target']!=y['target'] for x,y in pairs),
            training_groups=len({r['meta']['group_id'] for r in batch if r['kind']=='poem'}))
        (dest/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n','utf8')
        print(meta)
if __name__=='__main__':generate()
