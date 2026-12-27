"""Separate independent-attempt, self-review and public verifier feedback on student training tasks."""
from grade_aux import D,h,src,targets,grade,SandboxPool
from collections import Counter,defaultdict
import json,statistics
def main():
    refs=src()
    inputs=D/'repair_inputs.json'
    assert h(inputs.read_bytes())=='812be22e03819f76ee3e803c06cd45afcf8f785e2b7a3df2ad750f1ff611acdb'
    selected={r['id']:r for r in json.loads(inputs.read_bytes())}
    p=D/'repair_predictions.jsonl'
    rows=list(map(json.loads,p.read_bytes().splitlines()))
    assert len(rows)==len({(r['id'],r['arm'])for r in rows})==447
    previous={r['id']:r['status'] for r in map(json.loads,(D/'aux_grades.jsonl').read_bytes().splitlines())
              if (r['task'],r['arm'])in [('CODE','plain'),('PROGRAM','think')]}
    assert previous.keys()==selected.keys()
    grouped=defaultdict(list);cases=[]
    with SandboxPool(1)as sb:
        labels=targets({k:refs[k]for k in selected},sb)
        assert len(labels)==149
        for r in rows:
            uid=r['id'];base=selected[uid]
            assert r['task']==base['task']
            if r['arm']=='feedback':assert r['feedback']==base['feedback']
            verdict=grade(r,refs[uid],labels[uid],sb)
            row=dict(id=uid,task=r['task'],arm=r['arm'],prior=previous[uid],feedback=base['feedback'],
                     status=verdict,hit=verdict=='hit',tokens=r.get('tokens',0),thinking=r.get('reported_thinking')or 0)
            cases.append(row)
            grouped[r['task'],r['arm']].append(row)
    out={}
    for (k,m),g in sorted(grouped.items()):
        counts=Counter(x['status']for x in g)
        wins=sum(x['hit'] and x['prior']!='hit'for x in g)
        losses=sum(not x['hit'] and x['prior']=='hit'for x in g)
        abstain=sum((x['prior']=='hit')if x['feedback']=='pass'else x['hit']for x in g)
        out[k+'_'+m]=dict(n=len(g),before=sum(x['prior']=='hit'for x in g),after=counts['hit'],won=wins,lost=losses,only_repair_on_failure=abstain,
            mean_tokens=round(statistics.mean(x['tokens']for x in g),2),mean_thinking=round(statistics.mean(x['thinking']for x in g),2),status=counts)
        print(k,m,len(g),counts['hit'],wins,losses,abstain)
    (D/'repair_grades.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in cases))
    (D/'repair_stats.json').write_text(json.dumps(dict(scope='Training examples only, second-pass cost excludes generation of the initial draft. Gated repair is a replay statistic.',sha=h(p.read_bytes()),groups=out),indent=2))
if __name__=='__main__':main()
