"""Score generated diagnostic drawings locally. Only report aggregate results."""
import collections,hashlib,json,statistics
from decimal import Decimal
from pathlib import Path
import grade_v2 as grade
from harness.sandbox import SandboxPool
D=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=D/'transfer_math/records.jsonl'
    assert sha(p)=='6580249bab26f8807a07b1035139458f3f787a9d3074266b76915625a20acb36'
    records={r['id']:r for r in grade.load('transfer_math/records.jsonl')}
    assert len(records)==96 and not set(records).intersection(grade.rows)
    assert all(r['meta']['diagnostic_only'] and not r['meta']['eligible_for_training'] for r in records.values())
    grade.rows=records
    groups=collections.defaultdict(list)
    for k,r in records.items():groups[r['meta']['group_id']].append(k)
    assert len(groups)==48 and all(len(x)==2 for x in groups.values())
    arms={}; masks={};hashes={}
    with SandboxPool(1) as pool:
        for model in ('ma','mb'):
            name=model+'_predictions.jsonl'
            hashes[model]=sha(D/name)
            outputs=grade.load(name)
            assert len(outputs)==96 and set(o['id'] for o in outputs)==set(records)
            for mode in ('direct','program'):
                ok={}; valid=0;cost=[];finish=collections.Counter();family=collections.Counter()
                for out in outputs:
                    k=out['id'];m=records[k]['meta']
                    value=grade.evaluate(dict(id=k,image_sha256=out['image_sha256'],answer=out[mode],
                                              budget=-2 if mode=='program' else 0),pool)
                    valid+=int(value is not None)
                    ok[k]=value is not None and Decimal(value)==Decimal(str(m['answer']))
                    cost.append(out[mode+'_tokens'])
                    finish[out[mode+'_finish']]+=1
                    family[m['family']]+=int(ok[k])
                masks[model,mode]=ok
                arms[model+'_'+mode]=dict(correct=sum(ok.values()),by_family=family,valid=valid,
                    both_correct=sum(all(ok[i] for i in g) for g in groups.values()),
                    mean_tokens=round(statistics.mean(cost),2),finish=finish)
    paired={}
    for mode in ('direct','program'):
        a=masks['ma',mode];b=masks['mb',mode]
        paired[mode]=dict(only_compact=sum(a[i] and not b[i] for i in records),
            only_teacher=sum(b[i] and not a[i] for i in records),both=sum(a[i] and b[i] for i in records))
    result=dict(scope='Fresh 96 variants in known templates. Student-only, no replay training, no selection on diagnostic labels.',
       images=96,pairs=48,labels_sha256=sha(p),predictions_sha256=hashes,arms=arms,paired=paired)
    print(json.dumps(result,indent=2))
    (D/'learner_results.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
if __name__=='__main__':main()
