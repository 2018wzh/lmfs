"""Bootstrap deterministic code and public-history 20Q while Qwen4 produces diverse samples."""
from pool import *
from harness.sandbox import SandboxPool
from harness.object_policy import ObjectPolicy,format_object_public_context
from experiments.object20.run_student_gate4 import build_official_public_prompt
from train.build_v3_dataset import load_object_target_set,get_unseen_12_target_set,norm_text
gate=Gate(HERE/'replay')
rng=random.Random(2624)
test_arrays=[[],[-3],[1,1],[-2,-2,-2],[4,0,1,2,3,4,5,6,7,8,9],[-4,4,-3,3,2,-2,2,0],[9,9,6,-3,3,0,0,0],[0,0,1],[5,5,4,0,-5]]
test_arrays += [[rng.randrange(-18,19) for _ in range(15)] for i in range(4)]
filters=[
('even','even','x % 2 == 0',lambda x:not x%2),
('odd','odd','x % 2 != 0',lambda x:x%2!=0),
('nonnegative','non-negative','x >= 0',lambda x:x>=0),
('positive','strictly positive','x > 0',lambda x:x>0),
('negative','strictly negative','x < 0',lambda x:x<0),
('nonzero','nonzero','x != 0',lambda x:bool(x)),
('multiple_three','divisible by three','x % 3 == 0',lambda x:not x%3),
('small','of absolute value below 5','abs(x) < 5',lambda x:-5<x<5),
('square','perfect squares (including zero)','x >= 0 and int(x**0.5)**2 == x',lambda x:x in {i*i for i in range(10)}),
('repeat','present more than once','xs.count(x)>1',None),
('singleton','present exactly once','xs.count(x)==1',None)]
ops=[
('count','the number of occurrences','len(v)',lambda v:len(v)),
('distinct','the number of distinct values','len(set(v))',lambda v:len(set(v))),
('sum','the sum, counting duplicates','sum(v)',sum),
('unique_sum','the sum of distinct values','sum(set(v))',lambda v:sum(set(v))),
('ordered','the filtered list in original order, keeping duplicates','v',lambda v:v),
('unique','the distinct values in first occurrence order','list(dict.fromkeys(v))',lambda v:[x for i,x in enumerate(v) if x not in v[:i]]),
('sorted','the sorted ascending list including duplicates','sorted(v)',sorted),
('descending','the distinct values as a descending list','sorted(set(v), reverse=True)',lambda v:sorted(set(v))[::-1]),
('span','the maximum minus the minimum, or zero if none','max(v)-min(v) if v else 0',lambda v:sorted(v)[-1]-sorted(v)[0] if v else 0),
('last','the last matching value, or None if absent','v[-1] if v else None',lambda v:v[-1] if v else None),
('second','the second largest distinct matching value or None if fewer than two distinct matches','sorted(set(v))[-2] if len(set(v))>1 else None',lambda v:max(set(v)-{max(v)}) if len(set(v))>1 else None),
('max_run','the maximum frequency of one matching value, zero if empty','max((v.count(x) for x in set(v)),default=0)',lambda v:max(Counter(v).values(),default=0))]
def accept(sb,family,name,desc,code,fn):
    sig='def '+name+'(xs):'
    src=sig+'\n    '+code.replace('\n','\n    ')
    tests=[f'assert {name}({a!r}) == {fn(a)!r}' for a in test_arrays]
    res=sb.verify_code(src,tests)
    assert res['passed']==len(tests),(name,res.get('first_failure'))
    gate.add(row('code','code:'+family,pp.build_code_prompt(desc+'\n'+sig),src,source='v5_spec',tests=tests))
with SandboxPool(1) as sb:
    for key,pred,test,check in filters:
        for op,desc,ret,answer in ops:
            def oracle(a):
                counts=Counter(a)
                v=[x for x in a if (check(x) if check else (counts[x]>1)==(key=='repeat'))]
                return answer(v)
            spec=f'Given a list xs of integers from -1000 to 1000, retain entries that are {pred}. Return {desc}. Do not mutate xs.'
            accept(sb,op,op+'_'+key,spec,f'v = [x for x in xs if {test}]\nreturn '+ret,oracle)
    for width in range(2,8):
        for op,reduce,fun in [('sums','sum(w)',sum),('minima','min(w)',min),('maxima','max(w)',max),('distinct_counts','len(set(w))',lambda w:len(set(w))),('ranges','max(w)-min(w)',lambda w:max(w)-min(w)),('averages','sum(w)/len(w)',lambda w:sum(w)/len(w))]:
            def oracle(a):
                return [fun(a[i-width:i]) for i in range(width,len(a)+1)]
            spec=f'Return the list of {op.replace("_"," ")} of all contiguous windows of length {width} in the integer list xs, in order. An incomplete window is skipped. A range is the maximum minus minimum.'
            accept(sb,'windows_'+op,op+'_window_'+str(width),spec,f'res = []\nfor i in range(len(xs)-{width-1}):\n    w = xs[i:i+{width}]\n    res.append({reduce})\nreturn res',oracle)
facts=ROOT/'experiments/object20'
reserved=load_object_target_set(facts/'unseen_targets_48.json')|get_unseen_12_target_set()
policy=ObjectPolicy(mode='entropy_first')
for item in json.loads((facts/'object_facts_train.json').read_text('utf8'))['targets']:
    name=item['name'];aliases=item.get('aliases') or []
    if {norm_text(z) for z in [name,*aliases]}&reserved:continue
    pairs=[(q,v) for q,v in item['attributes'].items() if '符合以下两项' not in q and not any(a in q for a in [name,*aliases])]
    simple=[x for x in pairs if '“' not in x[0]]
    distinguishing=[x for x in pairs if '“' in x[0] and x[1]]
    if not distinguishing or not simple:continue
    rng.shuffle(simple)
    prompt=build_official_public_prompt(item['category'],include_category_hint=True)
    turns=[]
    for i,(q,yes) in enumerate(simple[:4]+distinguishing[:1]):
        context=format_object_public_context(prompt,turns,'AB'[i%2],20-i)
        if i in (1,3) and name not in context:
            gate.add(row('object','object:'+name,policy._ask_prompt(context),q,source='public_attribute_history',target_entity=name,target_aliases=aliases),part='train')
        turns.append(dict(action='ask',team='AB'[i%2],text=q,verdict='yes' if yes else 'no'))
    context=format_object_public_context(prompt,turns,'AB'[len(turns)%2],20-len(turns))
    if name not in context:
        gate.add(row('object','object:'+name,policy._guess_prompt(context),name,source='public_attribute_history',target_entity=name,target_aliases=aliases),part='train')
gate.save()
