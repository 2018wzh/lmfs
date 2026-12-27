"""Fixed expansion rule, using initial-answer confidence only. No learned thresholds."""
from grade_aux import D,src,h,statistics,Counter,defaultdict,json
from picture_grade import clean,load
BUDGETS=(0,128,320,896)
def expand(r):
    if r.get('finish')!='stop'or not r.get('answer') or r.get('head_confidence') is None:return 320
    if r['lowest_confidence']<.45:return 320
    if r['head_confidence']<.80:return 128
    return 0
def assess(group):
    res=defaultdict(list)
    for k,batch in group.items():
        assert set(batch)==set(BUDGETS)
        d=batch[0]
        for name in (*BUDGETS,'adaptive','retry320'):
            budget=(expand(d)if name=='adaptive'else 320 if name=='retry320'else name)
            follow=name in ('adaptive','retry320')and budget>0
            reply=batch[budget]
            chosen=d if follow and (reply.get('finish')!='stop' or not reply.get('answer'))else reply
            res[str(name)].append(dict(ok=chosen['correct'],used=budget,cost=reply['tokens']+(d['tokens'] if follow else 0),ms=reply['ms']+(d['ms'] if follow else 0),
                cut=reply.get('finish')=='length',gain=chosen['correct']and not d['correct'],loss=not chosen['correct']and d['correct']))
    out={}
    for name,a in res.items():
        out[name]=dict(n=len(a),hit=sum(x['ok']for x in a),cuts=sum(x['cut']for x in a),gained=sum(x['gain']for x in a),lost=sum(x['loss']for x in a),
            tokens=round(statistics.mean(x['cost']for x in a),3),mean_ms=round(statistics.mean(x['ms']for x in a),2),budgets=Counter(x['used']for x in a))
    return out
def main():
    inputs={k:r for k,r in src().items()if r['kind']in ('riddle','poem')}
    picture={r['id']:r for r in load(D/'picture_refs.jsonl')}
    path=D/'curve_responses.jsonl';rows=load(path)
    assert len(rows)==len({(r['id'],r['budget'])for r in rows})==1812
    sets=defaultdict(lambda:defaultdict(dict))
    for r in rows:
        assert 'error'not in r
        uid=r['id'];t=r['task']
        if t=='picture':
            ref=picture[uid]
            canonical=clean(ref['reference'])
            a=clean(r['answer'])
        else:
            ref=inputs[uid];assert ref['kind']==t
            canonical=ref['target'].strip();a=r['answer'].strip()
        r['correct']=bool(a)and r.get('finish')=='stop'and a==canonical
        for key in (t,'all'):sets[key][uid][r['budget']]=r
    out=dict(scope='Training-only, single teacher. Four independently generated budget settings. Adaptive policy is offline replay, including both passes. Base uses logprobs, later requests do not. Confidence unavailable or truncation uses the 320-token retry.',sha=h(path.read_bytes()),
             groups={k:assess(g)for k,g in sets.items()})
    (D/'curve_stats.json').write_text(json.dumps(out,indent=2))
    for k,g in out['groups'].items():print(k,{a:(c['hit'],c['tokens'])for a,c in g.items()})
if __name__=='__main__':main()
