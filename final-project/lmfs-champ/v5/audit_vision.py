"""Run locally on the completed V5 training-only Qwen4 audits."""
from pool import *
from harness.sandbox import SandboxPool
from collections import defaultdict
import math
symbols='--symbols' in sys.argv
root=HERE/('symbol_results' if symbols else 'vision_results')
root.mkdir(exist_ok=True)
jobs={}
for name in (('symbols',) if symbols else ('geometry','pictures','cast')):
    for r in load(HERE/name/'train.jsonl'):
        if r['prefix'] not in ('[PICTURE]','[CALC]','[CAST]'):continue
        if name=='cast' and len(r['meta']['visible_tiles']) not in (2,9):continue
        jobs[r['id']]=r
answers={r['id']:r for r in load(HERE/('symbol_answers.jsonl' if symbols else 'vision_answers.jsonl'))}
assert jobs.keys()==answers.keys()
counts=defaultdict(Counter)
verified=[]
pictures=[]
labels=[]
def clean(obj):
    return re.sub(r'[\s。!！：:,，.、?？*_]','',obj.get('text') or '') if obj.get('finish')=='stop' else ''
def normalized(lps):
    weights=[math.exp(v-max(lps)) for v in lps]
    return [w/sum(weights) for w in weights]
with SandboxPool(1) as sb:
    for rid,r in jobs.items():
        a=answers[rid]
        assert a['kind']==r['kind']
        kind=r['kind']
        if kind=='cast':kind+='_'+str(len(r['meta']['visible_tiles']))
        c=counts[kind];c['total']+=1
        if a.get('error'):
            c['error']+=1
            continue
        if kind=='picture':
            y=clean(a['pred'])
            ok=y==r['target']
            text=clean(a['text_only'])==r['target']
            swapped=clean(a['swapped'])==r['target']
            c['strict_visual']+=int(ok)
            c['text_only']+=int(text)
            c['swap_keeps_original']+=int(swapped)
            if ok and not (text or swapped):
                pictures.append(rid)
                c['grounded']+=1
        elif kind=='math':
            if a['pred']['finish']!='stop':
                c['truncated']+=1
                continue
            code=pp.strip_markdown_fences(a['pred']['text'] or '')
            if not code:
                c['empty']+=1
                continue
            res=sb.eval_math_calc(code,1.5)
            try:ok=res['status']=='done' and math.isclose(float(res['result']),float(r['meta']['answer']),rel_tol=1e-6,abs_tol=1e-6)
            except (TypeError,ValueError,KeyError):ok=False
            c['executed']+=int(res['status']=='done')
            c['matched']+=int(ok)
            if ok:verified.append(dict(id=rid,code=code))
        else:
            y=clean(a['pred']);z=clean(a['shift3'])
            stable=y in list('ABCDEFGHI') and z in list('ABCDEFGHI') and (ord(z)-65+3)%9==ord(y)-65
            c['correct']+=int(y==r['target'])
            c['stable']+=int(stable)
            if not (a['pred'].get('logp') and a['shift3'].get('logp')):continue
            p=normalized(a['pred']['logp'])
            q=normalized(a['shift3']['logp'])
            q=q[6:]+q[:6]
            c['complete_pair']+=1
            if stable and y==r['target'] and p.index(max(p))==q.index(max(q))==ord(y)-65:
                labels.append(dict(id=rid,p=[(a+b)/2 for a,b in zip(p,q)]))
                c['usable']+=1
dump(root/'math_codes.jsonl',verified)
dump(root/'cast_labels.jsonl',labels)
(root/'picture_ids.json').write_text(json.dumps(pictures))
(root/'audit.json').write_text(json.dumps(counts,indent=2))
print(json.dumps(counts))
