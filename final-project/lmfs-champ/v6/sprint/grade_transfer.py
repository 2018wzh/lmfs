"""Evaluate only the separately generated fresh diagnostic pool with the frozen calculator."""
import hashlib,json
from pathlib import Path
import grade_v2 as grade
from decimal import Decimal
from harness.sandbox import SandboxPool
D=Path(__file__).resolve().parent
p=D/'transfer_math/records.jsonl'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='6580249bab26f8807a07b1035139458f3f787a9d3074266b76915625a20acb36'
records={r['id']:r for r in map(json.loads,p.read_text('utf8').splitlines())}
assert len(records)==96 and records.keys().isdisjoint(grade.rows.keys())
assert all(r['meta']['diagnostic_only'] and not r['meta']['eligible_for_training'] for r in records.values())
grade.rows=records
data=grade.load('transfer_responses.jsonl')
assert len(data)==len({(v['id'],v['budget']) for v in data})==384 and not any(v.get('error') for v in data)
def run():
    scores={}
    with SandboxPool(1) as pool:
        for v in data:
            value=grade.evaluate(v,pool)
            gt=records[v['id']]['meta']['answer']
            scores[v['id'],v['budget']]={k:v[k] for k in ('tokens','reasoning','finish','wall_ms')}|dict(correct=value is not None and Decimal(value)==Decimal(str(gt)))
    out=grade.group_summary(list(records),scores)
    res=dict(scope='fresh training-side diagnostic only. 96 unseen drawings using known task families. No use for student training or model selection on target answers.',
             labels_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),arms=out)
    (D/'transfer_results.json').write_text(json.dumps(res,indent=2),'utf8')
    print([(k,r['correct'],r['both_correct'],r['mean_tokens'],r['finish']['length']) for k,r in out.items()])
if __name__=='__main__':run()
