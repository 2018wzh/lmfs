"""Post-hoc checks only. Run via remote_review.py in the frozen 5090 Dev directory.
Read prediction logs and public inputs first. Compare frozen predictions with the Dev-only
grader below. No student code execution, model calls, training, answer export or file writes.
"""
import zipfile, unicodedata
from decimal import Decimal
sm = Path('../../contracts/split_manifest.json').read_bytes()
assert sha256(sm).hexdigest()=='166a7f93067eeb0ea26083f75edfd08020ca42cde0a1a1ed11551153ba275d2d'
manifest=json.loads(sm)
banks=set(manifest['splits']['dev'])
assert len(banks)==28 and banks.isdisjoint(manifest['splits']['calib']+manifest['splits']['locked_holdout'])
def inputs():
    with zipfile.ZipFile('../gen2_dev_only.zip') as z:
        for bank in sorted(banks):
            assert re.fullmatch('[0-9]{2}',bank)
            buf=z.read(f'dev/{bank}/cards.json')
            assert sha256(buf).hexdigest()==manifest['bank_sha256'][bank]
            for j,c in enumerate(json.loads(buf),1):
                i=ident(f'bank-{bank}-{j:02d}')
                assert c['kind']==a[i]['kind']==b[i]['kind']
                yield i,c
def clean(s):
    s=s.rsplit('</think>',1)[-1].strip()
    if '<think>' in s:return ''
    return re.sub(r'^答案[：:]\s*','',s).strip()
def numeric(s):
    s=clean(str(s)).replace('−','-').strip()
    return Decimal(s) if re.fullmatch(r'[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)',s) else None
def norm(s):
    s=unicodedata.normalize('NFKC',s).casefold().strip()
    return ''.join(c for j,c in enumerate(s) if c in '-+−' or (c=='.' and j+1<len(s) and s[j+1].isdigit()) or not(c.isspace() or unicodedata.category(c).startswith('P')))
def aliases(k,ref):
    if k=='object':ref=ref.split('。',1)[0]
    if k=='cast':
        first,_,rest=ref.partition('\n')
        ref=first.split('（',1)[0]+'/'+rest.partition('：')[2]
    vs=[s for t in ref.splitlines()for s in re.sub(r'^\s*(?:其他可接受写法|可接受答案|acceptable answers)\s*[:：]\s*','',t,flags=re.I).split('/')]
    return {norm(s) for s in vs if norm(s)}
def grid(s):
    s=clean(s)
    if not s:return None
    try:
        if s.startswith('['):g=json.loads(s)
        else:
            lines=[v.strip() for v in s.splitlines()if v.strip()]
            if not all(re.fullmatch('[0-9]+',v) for v in lines):return None
            g=[list(map(int,line))for line in lines]
        if not g or not all(t and isinstance(t,list) and all(type(c)==int and 0<=c<=9 for c in t)for t in g) or len({len(t)for t in g})!=1:return None
        return tuple(map(tuple,g))
    except (ValueError,TypeError):return None
def xf(g,op):
    g=tuple(map(tuple,g))
    tr=lambda a:tuple(zip(*a))
    h=lambda a:tuple(row[::-1]for row in a)
    return {'id':g,'rot90':tr(g[::-1]),'rot270':tr(h(g)),'rot180':h(g[::-1]),'transpose':tr(g),
            'flip_h':h(g),'flip_v':g[::-1],'anti_transpose':tr(h(g[::-1]))}[op]
def mapped(row,prompt):
    # Regenerate only the eight public view prompt hashes. Pair to request by ID, never by finish order.
    work=ev(row,'arc_batch')
    if not work:return Counter(),0,0
    dec=json.JSONDecoder()
    examples=[]
    for m in re.finditer(r'--Example \d+--\s*INPUT:\s*',prompt):
        x,n=dec.raw_decode(prompt[m.end():])
        t=prompt[m.end()+n:]
        y,_=dec.raw_decode(t[re.match(r'\s*OUTPUT:\s*',t).end():])
        examples.append((x,y))
    test,_=dec.raw_decode(prompt[re.search(r'--Test Input--\s*',prompt).end():])
    hashes={}
    for op in work[0]['attempted']:
        compact=lambda m:'\n'.join(''.join(map(str,r)) for r in xf(m,op))
        blocks=[f'--Example {j}--\nINPUT:\n{compact(x)}\nOUTPUT:\n{compact(y)}' for j,(x,y)in enumerate(examples)]
        blocks.append('--Test Input--\n'+compact(test))
        p='[GRID]\n'+'\n'.join(blocks)+'\n仅输出测试输入对应的紧凑数字网格。\n答案：'
        digest=sha256(p.encode()).hexdigest()
        assert digest not in hashes
        shape=lambda v:(len(v),len(v[0]))
        ys={shape(xf(y,op))for x,y in examples}
        constraint=shape(xf(test,op)) if all(shape(x)==shape(y)for x,y in examples) else next(iter(ys)) if len(ys)==1 else None
        hashes[digest]=(op,constraint)
    links={r['request']:r['prompt_sha'] for r in ev(row,'dispatch')}
    counts=Counter()
    done=0
    for r in row['requests']:
        if r['stage']!='repair':continue
        sig=links.get(r.get('request_id'))
        if sig not in hashes:continue
        op,shape=hashes[sig]
        done+=1
        t=clean(r['text'])
        if shape and not re.fullmatch(rf'[0-9]{{{shape[1]}}}(?:\n[0-9]{{{shape[1]}}}){{{shape[0]-1}}}',t):continue
        m=grid(t)
        if m:
            counts[xf(m,{'rot270':'rot90','rot90':'rot270'}.get(op,op))]+=1
    return counts,done,work[0]['completed']
def codekey(s):return s.strip().replace('\r\n','\n')
def known_text():
    # Same question, same frozen Dev snapshot and exact already-accepted program only.
    known=defaultdict(set)
    checked=set()
    for k in range(1,4):
        for tag,m in json.loads(Path('final7/atlas%d.json'%k).read_bytes())['runs'].items():
            assert tag not in checked and re.fullmatch(r'[a-z0-9_]+',tag)
            checked.add(tag)
            buf=(Path(tag)/'dev28/dev_v41_details.jsonl').read_bytes()
            assert sha256(buf).hexdigest()==m['source_sha256']
            for line in buf.splitlines():
                if b'"code"' not in line:continue
                r=json.loads(line)
                if r['kind']!='code':continue
                i=ident(r['id'])
                assert a[i]['kind']=='code'
                for pos in ('fast','final'):
                    if r[pos+'_grade']=='correct':known[i].add(codekey(r[pos]))
    assert len(checked)==189
    return known
def propose(row,prompt):
    k=row['kind']
    req=row['requests']
    meta=(row['diagnostics'].get('verify') or {}).get('meta',{})
    cand=defaultdict(list)
    obs={}
    native=ev(row,'native_segment')
    if native and native[0]['state']=='closed':
        n=native[0]
        t=next(t for t in req if t.get('request_id')==n['continuation'])
        assert t['text'].count('</think>')==1 and t['token_ids'].count(248069)==1
        out=t['text'].split('</think>')[1].strip()
        assert out
        if k=='math':out=clean(out).replace(',','').replace('−','-')
        else:out=out.strip('「」“”《》"。')
        cand['native'].append(out)
    if k=='math':
        cand['calc']=[c['value']for c in meta.get('clusters',[])]
    if k=='arc':
        summary={grid(g):n for g,n in meta.get('vote_counts',{}).items()}
        mapped_votes,seen,completed=mapped(row,prompt)
        d=ev(row,'arc_d4')
        if d:
            full=len(mapped_votes)>0 and sum(mapped_votes.values())==d[0]['valid_votes'] and max(mapped_votes.values())==d[0]['winner_votes'] and seen==completed
            obs.update(mapped=seen,completed=completed,verified=full,vote_summary=bool(summary))
            if full:
                if summary:assert summary==mapped_votes
                cand['vote']=list(mapped_votes)
            elif summary:cand['vote']=list(summary)
            elif mapped_votes:cand['view_only']=list(mapped_votes)
        else:assert not summary
    if k=='picture':
        eligible={v['request']for v in ev(row,'picture_check') if v['stage']=='alternate' and v['status']=='accepted'}
        cand['short']=[clean(t['text']).splitlines()[0].strip(" \t「」『』“”‘’\"'《》。") for t in req if t.get('request_id') in eligible]
    if k in ('riddle','poem'):cand['verse'if k=='poem'else 'short']=list(meta.get('origins',{}))
    if k=='code':
        cand['known_code']=[codekey(t['text'])for t in req if t['stage']=='branch' and t['max_tokens']>=512]
        if re.fullmatch(r'\d+/\d+',row['final_reason']):obs['tests']=row['final_reason']
    if k=='cast':
        meta=row['diagnostics']['cast_multi']
        cand['leaders']=list(meta['per_shift_top1'])
        lead,n=Counter(cand['leaders']).most_common(1)[0]
        assert len(cand['leaders'])==3
        obs['majority_change']=n>=2 and lead!=row['final']
        if obs['majority_change']:cand['majority']=[lead]
    if k=='object':
        cand['list']=row['diagnostics']['top_candidates']
        assert len(req)==1
        obs.update(count=len(cand['list']),finish=req[0]['finish_reason'],tokens=len(req[0]['token_ids']),ms=round(row['final_ms'],1),limit=req[0]['max_tokens'],first=row['fast_grade'],final=row['final_grade'])
    return cand,obs
def compare(i,row,card,props,known):
    k=row['kind']
    cand,obs=props
    if k=='math':
        ref=card['reference'].strip()
        number=Decimal(re.fullmatch(r'直接作答：([^\n]+)\n求助单选：([A-D])',ref)[1])
        ok=lambda s:numeric(s)==number
        if row['final_grade']!='correct':
            cs=row['diagnostics']['verify']['meta'].get('clusters',[])
            obs['matched_asts']=[c['distinct_asts'] for c in cs if ok(c['value'])]
            obs['matched_slots']=sorted({s for c in cs if ok(c['value'])for s in c['sources']if re.fullmatch(r'CALC[0-9]+',s)})
            y=numeric(row['final'])
            if y is not None:
                obs['close_error']=0<abs(y-number)<Decimal('1e-9')
                obs['sign_error']=bool(number!=0 and y==-number)
    elif k=='arc':
        target=grid(card['reference'])
        assert target
        ok=lambda g:(grid(g) if isinstance(g,str) else g)==target
        if row['final_grade']!='correct':
            g=grid(row['final'])
            if g and (len(g),len(g[0]))==(len(target),len(target[0])):
                obs['cell_errors']=sum(u!=v for t,w in zip(g,target) for u,v in zip(t,w))
                obs['same_palette']=set(sum(g,()))==set(sum(target,()))
            else:obs['bad_shape']=True
            if ev(row,'arc_batch'):
                votes,seen,complete=mapped(row,card['prompt'])
                if obs.get('verified'):obs['correct_votes']=votes[target]
    elif k=='poem':
        title,_,body=card['reference'].strip().partition('\n待填部分\n')
        gap,sep,full=body.partition('\n完整原文\n')
        assert sep and title!='《国风·卫风·木瓜》'
        verse=lambda s:''.join(c for c in s if not c.isspace() and c not in "，。！？；、：,.!?;:《》“”‘’「」『』\"'")
        allowed={verse(gap),verse(full)}
        ok=lambda s:verse(s)in allowed
        if row['final_grade']!='correct':
            y=verse(row['final'])
            obs['verse_diff']=min((sum(u!=v for u,v in zip(y,g))for g in allowed if len(g)==len(y)),default=None)
    elif k=='code':
        ok=lambda s:codekey(s) in known[i]
    else:
        allowed=aliases(k,card['reference'].strip())
        ok=lambda s:norm(s)in allowed
    for key in ('fast','final'):
        if k!='code' or row[key+'_grade']=='correct':assert ok(row[key])==(row[key+'_grade']=='correct'),(i,key,k)
    hits=[name for name,pool in cand.items()if any(map(ok,pool))]
    if k=='object':assert ('list'in hits)==row['object_top5_correct']
    if 'native'in cand:
        obs['native_match']='native'in hits
        n=cand['native'][0]
        obs['native_same_final']=(numeric(n)==numeric(row['final'])) if k=='math' else (norm(n)==norm(row['final']))
    obs['reserve']=[] if row['final_grade']=='correct'else hits
    return obs
def main():
    init={(i,s):propose(row[i],c['prompt']) for i,c in inputs() for s,row in (('a',a),('b',b))}
    known=known_text()
    checked={}
    for i,c in inputs():
        pair={s:compare(i,row[i],c,init[i,s],known) for s,row in (('a',a),('b',b))}
        checked[i]={'k':a[i]['kind'],'same_final':a[i]['final']==b[i]['final'],'same_fast':a[i]['fast']==b[i]['fast'],**pair}
    assert len(checked)==448
    print(json.dumps(checked,separators=(',',':')))
main()
