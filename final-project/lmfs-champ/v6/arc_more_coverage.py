"""CPU-only coverage check. The solver gets public example pairs and one test input only."""
from pathlib import Path
from collections import Counter
import sys,hashlib,json,time,re,zipfile
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent)]
from contracts.build_split_manifest import source_paths,read_cards
from contracts.prompt_protocol import grid_to_compact
from harness.solvers import _parse_arc_examples
from harness.arc_cpu_solver import solve_arc_cpu as baseline
import importlib.util
import harness
harness.__path__=[str(here/'engine/harness')]+list(harness.__path__)
path=here/'engine/harness/arc_more.py'
spec=importlib.util.spec_from_file_location('extra',path)
lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib)

def run(examples):
    observed=[]
    for pairs,test in examples:
        start=time.perf_counter()
        ref=baseline(pairs,test)
        plan=lib.solve_arc_cpu(pairs,test,budget_ms=180)
        ms=(time.perf_counter()-start)*1000
        observed.append((ref,plan,ms))
    return observed

def judge(obs,expected):
    counters=Counter();cost=[];rules=Counter()
    assert len(obs)==len(expected)
    for (old,result,ms),gold in zip(obs,expected):
        cost.append(ms)
        counters['total']+=1
        if old:
            counters['old_tried']+=1
            counters['old_correct']+=int(old['output']==gold)
            assert old['output']==result['output']
        if result:
            ok=result['output']==gold
            counters['tried']+=1
            counters['correct']+=int(ok)
            if not old:
                key=result['rule'].split("'")[1]
                rules[key+('_correct' if ok else '_wrong')]+=1
    return dict(counts=counters,increment_by_rule=rules,p95_pair_of_calls_ms=round(sorted(cost)[int(.95*(len(cost)-1))],2))

def main():
    zpath=Path(sys.argv[1])
    assert hashlib.sha256(zpath.read_bytes()).hexdigest()=='aa09d42bcff647430f95cdbcbab8146ede6d2cb08adb568fe0e1373ef71a6cbe'
    with zipfile.ZipFile(zpath) as z:
        extra=[x for x in map(json.loads,z.read('items.jsonl').decode('utf-8-sig').splitlines()) if x['kind']=='arc']
    test=[([(s['input'],s['output']) for s in x['meta']['examples']],x['meta']['test_input']) for x in extra]
    result={'b2':judge(run(test),[x['answer'] for x in extra])}
    root=source_paths()[0]; m=json.loads((here.parent/'contracts/split_manifest.json').read_text('utf8'))
    dev=m['splits']['dev']
    assert len(set(dev))==len(dev)==28 and set(dev).isdisjoint(m['splits']['calib']+m['splits']['locked_holdout'])
    def cards():
        for bank in dev:
            for c in read_cards(root/bank/'cards.json',m['bank_sha256'][bank]):
                if c['kind']=='arc':yield c
    obs=run([_parse_arc_examples(c['prompt']) for c in cards()])
    assert len(obs)==56
    gold=[json.loads(c['reference'].strip()) for c in cards()]
    result['dev']=judge(obs,gold)
    result['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    print(result)
    (here/'arc_more_coverage.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
if __name__=='__main__':main()
