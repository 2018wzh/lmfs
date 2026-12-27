from pathlib import Path
import json,gzip,hashlib,io,re,sys,unicodedata,collections,base64
from decimal import Decimal,InvalidOperation
from collections import Counter,defaultdict
import ast,math
assert __debug__
assert Path.cwd().name=='review'
tmp=Path(sys.argv[1])
a=json.loads(Path('dev.json').read_bytes())
mraw=Path('../../../contracts/split_manifest.json').read_bytes()
assert hashlib.sha256(mraw).hexdigest()=='166a7f93067eeb0ea26083f75edfd08020ca42cde0a1a1ed11551153ba275d2d'
m=json.loads(mraw)
dev=m['splits']['dev']
assert len(dev)==28 and len(set(dev))==28 and set(dev).isdisjoint(m['splits']['calib']+m['splits']['locked_holdout'])
assert {i.split('-')[1] for i in a['questions']}==set(dev)
model=gzip.decompress((tmp/'observed.gz').read_bytes())
assert hashlib.sha256(model).hexdigest()=='fe6e103c8d450f25eeafd635d681809c8a97f48ad2eba31bca940da9653c4d2b'
model=json.loads(model)
def norm(s):
    s=unicodedata.normalize("NFKC",s).casefold().strip()
    return "".join(c for i,c in enumerate(s) if c in "-+−" or (c=="." and i+1<len(s) and s[i+1].isdigit()) or not(c.isspace() or unicodedata.category(c).startswith("P")))
def aliases(kind,ref):
    if kind=="cast":
        first,_,rest=ref.partition("\n")
        ref=first.split("（",1)[0]+"/"+rest.partition("：")[2]
    lines=[]
    for line in ref.splitlines():
        lines.extend(re.sub(r"^\s*(?:其他可接受写法|可接受答案|acceptable answers)\s*[:：]\s*","",line,flags=re.I).split("/"))
    return {norm(x) for x in lines if norm(x)}
def iteration():
    for b in sorted(dev):
        assert re.fullmatch(r'\d\d',b)
        raw=(Path('../../../../final-bench/benchmark/banks')/b/'cards.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==m['bank_sha256'][b]
        cards=json.loads(raw)
        assert len(cards)==16
        for j,c in enumerate(cards,1):
            i=f'bank-{b}-{j:02d}'; k=c['kind']; assert k==a['questions'][i]['kind']
            if k=='object':continue
            assert model[i]['kind']==k
            yield i,k,c,model[i]['runs'],a['questions'][i]['runs']

def as_num(t):
    t=t.replace('−','-').strip()
    return Decimal(t) if re.fullmatch(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)",t) else None
def firstline(t):
    t=re.sub(r'^答案[：:]\s*','',t.strip()).strip()
    return t.splitlines()[0].strip(" \t「」『』“”‘’\"'《》。") if t else ''
def asgrid(t):
    if isinstance(t,list):g=t
    else:
        t=t.strip()
        if not t:return ()
        if t.startswith('['):
            try:g=json.loads(t)
            except ValueError:return ()
        else:
            lines=[n.strip() for n in t.splitlines() if n.strip()]
            if not all(re.fullmatch('[0-9]+',line)for line in lines):return ()
            g=[[int(x) for x in line] for line in lines]
    if not g or type(g)!=list or not all(type(line)==list and line and all(type(x)==int and 0<=x<=9 for x in line)for line in g)or len(set(map(len,g)))!=1:return ()
    return tuple(map(tuple,g))
def variants(g):
    if not g:return set()
    out=set()
    for i in range(4):
        out.update((g,g[::-1]))
        g=tuple(zip(*g[::-1]))
    return out
def stat(proof_dir):
    per={tag:defaultdict(Counter)for tag in a['runs']}
    anchors=defaultdict(dict)
    holes=defaultdict(Counter)
    for i,k,c,r,z in iteration():
        ref=c['reference'].strip()
        if k=='cast':continue
        prior={u[when]for u in r.values()for when in ('fast','final') if u[when+'_grade']=='correct'}
        for tag,t in r.items():
            w=per[tag][k]
            w['items']+=1
            v=t['verify'];req=t['requests']
            fast=t['fast_grade']=='correct';final=t['final_grade']=='correct'
            w['final']+=int(final);w['fast']+=int(fast)
            w['lost_fast']+=int(fast and not final)
            w['lift']+=int(not fast and final)
            B=fast or final; C=B
            if k=='math':
                gold=Decimal(re.fullmatch(r'直接作答：([^\n]+)\n求助单选：([A-D])',ref)[1])
                f=as_num(t['fast']);y=as_num(t['final'])
                assert (f==gold)==fast and (y==gold)==final
                clusters=v.get('clusters',[])
                vals=[as_num(c1['value']) for c1 in clusters]
                C= B or gold in vals
                if not B and C:
                    w['lost_other_cluster']+=1
                    ix=vals.index(gold)
                    w['miss_rank_'+str(ix+1)]+=1
                    w['miss_support_'+str(clusters[ix]['distinct_asts'])]+=1
                near=bool(y is not None and 0<abs(y-y.to_integral_value())<Decimal('1e-9'))
                cand=y.to_integral_value() if near else y
                w['near_int']+=int(near);w['near_gain']+=int(not final and cand==gold);w['near_loss']+=int(final and cand!=gold)
                flag=any(x['has_fast'] and as_num(x['value'])==y for x in clusters) and f is not None and f!=y
                w['same_cluster_delta']+=int(flag)
                w['same_cluster_gain']+=int(flag and fast and not final);w['same_cluster_loss']+=int(flag and not fast and final)
                if near or flag or C and not B:
                    anchors[k].setdefault(i,{})[tag]=dict(near=near,flag=flag,rescued_exact=bool(near and cand==gold),lost_cluster=C and not B)
            if k in ('riddle','picture'):
                allowed=aliases(k,ref)
                assert (norm(t['fast'])in allowed)==fast and (norm(t['final'])in allowed)==final
                vals=[firstline(x['text']) for x in req] if k=='picture' else list(v.get('origins',{}))
                C=B or any(norm(x)in allowed for x in vals)
                if C and not B:anchors[k].setdefault(i,{})[tag]='unselected_strict_match'
            if k=='arc':
                gold=asgrid(ref)
                assert gold and (asgrid(t['fast'])==gold)==fast and (asgrid(t['final'])==gold)==final
                vote={asgrid(g) for g in v.get('vote_counts',{})}
                C=B or gold in vote
                variants_any={u for x in req if x['stage']!='fast' for u in variants(asgrid(x['text']))}
                w['possible_with_free_rotation']+=int(C or gold in variants_any)
                if not B and (C or gold in variants_any):anchors[k].setdefault(i,{})[tag]='logged_losing_vote' if C else 'unknown_direction'
            if k=='poem':
                _,_,body=ref.partition('\n待填部分\n');gap,s,full=body.partition('\n完整原文\n');assert s
                # This frozen subset contains no title requiring the historical
                # variant correction. Verify both saved grades before use.
                normalize=lambda text:''.join(c for c in text if not c.isspace() and c not in "，。！？；、：,.!?;:《》“”‘’「」『』\"'")
                accepted={normalize(full),normalize(gap)}
                assert (normalize(t['fast'])in accepted)==fast and (normalize(t['final'])in accepted)==final
                C=B or any(normalize(x) in accepted for x in v.get('origins',{}))
                if C and not B:anchors[k].setdefault(i,{})[tag]='unselected_match'
            if k=='code':
                # Never execute generated programs, never include test cases. Only same-question known accepted text.
                def canon(y):return y.strip().replace('\r\n','\n')
                known={canon(x) for x in prior}
                C=B or bool(set(canon(x['text'])for x in req if x['max_tokens']==512)&known)
                if C and not B:anchors[k].setdefault(i,{})[tag]='exact_known_program'
            w['final_or_fast']+=int(B);w['any_verified']+=int(C)
            if not prior:
                holes[k]['never_positive_observations']+=1
                if C:holes[k]['positive_in_reserve']+=1
    result=dict(scope='Only the original frozen public Dev IDs. Post hoc scoring. No new model, no raw answer export, no execution of generated code. Candidate set is incomplete.',runs=per,exceptions=anchors,stable=holes)
    (proof_dir/'reserve_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=True),'utf8')
    for tag,table in per.items():print(tag,{k:(v['final'],v['final_or_fast'],v['any_verified']) for k,v in table.items()},table['math']['near_gain'],table['math']['near_loss'])
    print({k:list(t)for k,t in anchors.items()})
if __name__=='__main__':stat(Path('final_two'))
