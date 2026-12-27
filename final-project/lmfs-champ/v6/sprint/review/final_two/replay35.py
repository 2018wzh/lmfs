"""Offline proposal audit. Only already graded Dev traces and the locked local snapshot. No stored online artifact."""
from pathlib import Path
from collections import Counter
import re,sys,base64,json,zlib,unicodedata,hashlib
from decimal import Decimal
def solve(k,public,d,old):
    # No per-question choices, no label, no registry of reference answers.
    v=(d.get('verify') or {}).get('meta') or {}
    if k=='math':
        text=old.strip().replace('−','-')
        if re.fullmatch(r'[-+]?(?:\d+(\.\d*)?|\.\d+)',text):
            x=Decimal(text); y=x.to_integral_value()
            if 0<abs(x-y)<Decimal('1e-9'):return 'round_probe',format(y,'f')
    if k=='arc' and d.get('final_source','').startswith('arc_d4_vote_'):
        counts=[]; decoder=json.JSONDecoder()
        for marker in re.finditer(r'--Example \d+--\s*INPUT:\s*',public):
            _,used=decoder.raw_decode(public[marker.end():])
            tail=public[marker.end()+used:]; start=re.match(r'\s*OUTPUT:\s*',tail)
            y,_=decoder.raw_decode(tail[start.end():]);counts.append(len({i for t in y for i in t}))
        pool=sorted(v.get('vote_counts',{}).items(),key=lambda e:-e[1])
        if len(pool)<2 or len(counts)<2 or pool[0][1]<2 or pool[0][1]==pool[1][1]:return None
        def valid(s):
            n=len({i for t in json.loads(s) for i in t})
            if len(set(counts))==1:return n==counts[0]
            return 1 in counts or n>1
        if valid(pool[0][0]):return None
        alts=[grid for grid,n in pool[1:] if valid(grid)]
        if len(alts)==1:return 'arc',json.loads(alts[0])
    if k=='cast':
        tops=d['cast_multi'].get('per_shift_top1',[])
        if len(tops)==3:
            name,n=Counter(tops).most_common(1)[0]
            if n>=2 and name!=old:return 'cast',name
def norm(s):
    s=unicodedata.normalize("NFKC",s).casefold().strip()
    return "".join(c for i,c in enumerate(s) if c in "-+−" or (c=="." and i+1<len(s) and s[i+1].isdigit()) or not(c.isspace() or unicodedata.category(c).startswith("P")))
def mark(k,ref,answer):
    if k=='arc':
        if isinstance(answer,str):
            s=answer.strip()
            answer=json.loads(s)if s.startswith('[') else [[int(c)for c in l.strip()]for l in s.splitlines() if l.strip()]
        return answer==json.loads(ref)
    if k=='math':
        m=re.fullmatch(r"直接作答：([^\n]+)\n求助单选：([A-D])",ref)
        assert m
        return Decimal(answer.replace("−","-").strip())==Decimal(m[1])
    if k=='cast':
        first,_,rest=ref.partition('\n')
        vals=(first.split("（",1)[0]+"/"+rest.partition("：")[2]).split('/')
        return norm(answer)in {norm(t) for t in vals if norm(t)}
    raise ValueError(k)
def run(tags):
    assert __debug__ and Path.cwd().name=='sprint7'
    base=Path('mb_tuning/runner') if Path.cwd().parent.name=='v6_review_1224' else Path('shared_p305/runner')
    root=Path('../payload/dev') if base.parts[0]=='mb_tuning' else Path('../../lmfs-v5/benchmark/banks')
    raw=(base/'contracts/split_manifest.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='166a7f93067eeb0ea26083f75edfd08020ca42cde0a1a1ed11551153ba275d2d'
    m=json.loads(raw);dev=m['splits']['dev']
    assert len(dev)==len(set(dev))==28 and set(dev).isdisjoint(m['splits']['calib']+m['splits']['locked_holdout'])
    cards={}
    for b in dev:
        data=(root/b/'cards.json').read_bytes()
        assert hashlib.sha256(data).hexdigest()==m['bank_sha256'][b]
        for i,c in enumerate(json.loads(data),1):
            if c['kind'] in ('cast','arc','math'):cards[f'bank-{b}-{i:02d}']=c
    assert len(cards)==168
    out={}
    for tag in tags:
        assert re.fullmatch('[a-z0-9_]+',tag)
        d=Path(tag);m=json.loads((d/'report.json').read_text());s=m['summary']
        assert s['snapshot']=='local_bank_sha256'and s['total']==448 and s['calib_requests']==s['locked_holdout_requests']==0
        assert m['id_fingerprint']=='ceaa4cc85bc2d60a3ec656d849a4abb4ba5e0d01bb53d8504c2e6615e95b6926'
        rows={r['id']:r for r in map(json.loads,(d/'dev28/dev_v41_details.jsonl').open()) if r['kind'] in ('cast','arc','math')}
        assert rows.keys()==cards.keys()
        props={i:solve(r['kind'],cards[i]['prompt'],r['diagnostics'],r['final'])for i,r in rows.items()}
        changes={};meta=Counter()
        for i,r in rows.items():
            k=r['kind'];assert cards[i]['kind']==k
            if k=='arc':meta['vote']+=int(r['diagnostics'].get('final_source','').startswith('arc_d4_vote_'))
            if k=='cast':meta['triple']+=int(len(r['diagnostics']['cast_multi'].get('per_shift_top1',[]))==3)
            if not props[i]:continue
            ref=cards[i]['reference'].strip()
            test,new=props[i]
            was=r['final_grade']=='correct'
            assert mark(k,ref,r['final'])==was
            after=mark(k,ref,new)
            changes[i]=[test,'gain' if after and not was else 'loss' if was and not after else 'same']
        out[tag]={'deltas':changes,'check':meta}
    return out
if __name__=='__main__':print(base64.b64encode(zlib.compress(json.dumps(run(sys.argv[1:])).encode(),9)).decode())
