"""Assess whether extra pixels, rather than another decode, affected the paired answer."""
from pathlib import Path
import json,statistics,hashlib,sys,collections,random
from grade_native import same
D=Path(__file__).resolve().parent
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main(tag):
    f=D/(tag+'.jsonl');m=json.loads((D/(tag+'.finish.json')).read_bytes())
    assert m['sha']==digest(f)
    items=list(map(json.loads,f.read_bytes().splitlines()))
    labels=D/'fine_truth.json'
    assert digest(labels)=='0d301ba15b32a03940e0e5134e27c5a7a5bc894efc3feda41e2199d86b707613'
    refs=json.loads(labels.read_bytes())
    assert len(items)==len({t['id']for t in items})==len(refs)==108
    stats=collections.Counter()
    details=[];effects=collections.defaultdict(list)
    for t in items:
        q=refs[t['id']]
        if not t['viewed']:stats['no_view']+=1;continue
        assert t['low']['query']==t['high']['query']
        stats['viewed']+=1;stats['different_pixels']+=int(t['distinct'])
        stats['identified_region']+=int(t['action']==q['action'])
        x,y,u,v=t['box'];x1,y1,u1,v1=q['box'];inside=x<=x1 and y<=y1 and u>=u1 and v>=v1
        stats['contains_expression']+=int(inside)
        a=bool(same(t['low']['value'],q['answer']));b=bool(same(t['high']['value'],q['answer']))
        effects[q['pair']].append(int(b)-int(a))
        stats.update(dict(low=int(a),high=int(b),gained=int(b and not a),lost=int(a and not b),
             low_closed=int(t['low']['status']=='closed'),high_closed=int(t['high']['status']=='closed')))
        details.append(dict(id=t['id'],matched_action=t['action']==q['action'],inside=inside,low_correct=a,high_correct=b))
    rng=random.Random(1038)
    groups=list(map(sum,effects.values()))
    boot=sorted(sum(rng.choices(groups,k=len(groups)))for _ in range(8000))if groups else None
    report=dict(scope='Training-side only. One 336x252 overview and one student-generated region. Compare the same crop from the original 1440x1080 image versus a downsampled-then-upscaled image. Same prompt, action, output budget and detail dimensions. This controlled test is not production traffic.',
              n=108,paired95_counts=[boot[199],boot[7799]]if boot else None,stats=stats,weight=m['weight'],sha=m['sha'])
    print(report)
    (D/(tag+'.summary.json')).write_text(json.dumps(report,indent=2))
    (D/(tag+'.checks.jsonl')).write_text(''.join(json.dumps(x)+'\n'for x in details))
if __name__=='__main__':main(sys.argv[1])
