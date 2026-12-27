"""Validate only the reviewed archive revision, with no feedback of validation items."""
import ast,shutil,sys,tarfile,io
from pool import *
from batch60_rules import transform
from short_arc import compact
from harness.sandbox import SandboxPool
src=HERE/'incoming/arc_fixed_60'
items=load(src/'items.jsonl')
assert len(items)==60 and len({r['id'] for r in items})==60
gate=Gate(HERE/'extra60')
picture_keys={}
existing=set()
seen_images=set()
for directory in ('','pictures','symbols','geometry','cast','s1','s2','rules','verses','long_verse','replay','q4_text'):
    for part in ('train','dev','check'):
        path=HERE/directory/(part+'.jsonl')
        if not path.exists():continue
        for r in load(path):
            if r['kind']=='picture':picture_keys.setdefault(r['target'],set()).add(part)
            if r['image']:seen_images.add(r['meta']['image_sha256'])
            existing.add((r['prompt'],r['target']))
groups={}
report={}
seen=set()
count=Counter()
probes=[]
# Assign by rule id, never split a paired image or variant. Keep repeated answers in the training group.
for r in items:
    k=r['kind'];m=r['meta'];rid=r['id']
    g='team60_'+r['group_id']
    part=split(g)
    if k=='picture':
        history=set().union(*(picture_keys.get(x,set()) for x in [r['answer'],*r['aliases']]))
        if history & {'dev','check'}:part='quarantine'
        elif history:part='train'
    if k=='arc':
        # Same family stays together; all three families in this package are training extensions.
        g='team60_arc_'+m['family']
        part='train'
    groups[r['group_id']]=(g,part)
with SandboxPool(1) as sb:
    for r in items:
        k=r['kind'];m=r['meta'];rid=r['id'];n=int(rid[-2:])
        g,part=groups[r['group_id']]
        details=dict(group=g,split=part,admitted=[],flags=[])
        report[rid]=details
        if part=='quarantine':continue
        image=''
        if r['image']:
            file=(src/r['image']).resolve()
            assert file.is_relative_to(src.resolve()) and file.is_file()
            sha=v3.file_sha256(file)
            assert sha not in seen and sha not in seen_images
            seen.add(sha)
            image='images/team60/'+file.name
            dest=gate.out/image
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(file,dest)
        options=[]
        if k=='arc':
            examples=m['examples'];private=m['private_checks']
            pairs=examples+private
            assert len(private)>=2
            for test in pairs+[dict(input=m['test_input'],output=r['answer'])]:
                assert transform(n,test['input'])==test['output']
                count['arc_grids_checked']+=1
                for a in [test['input'],test['output']]:
                    assert pp.grid_to_compact(a).replace('\n','') not in gate.ex['arc_grids']
            for i,ok in [(0,True),(m['counterexample']-1,False)]:
                assert (transform(n,examples[i]['input'],True)==examples[i]['output'])==ok
            code=m['program']
            ast.parse(code)
            solved=sb.run_arc_program(code,[(t['input'],t['output']) for t in pairs],m['test_input'])
            assert solved['status']=='done' and solved['test_output']==r['answer']
            if 9<=n<=16:
                code=compact(n)
                again=sb.run_arc_program(code,[(t['input'],t['output']) for t in pairs],m['test_input'])
                assert again.get('test_output')==r['answer'] and again['status']=='done'
                details['compact']=True
                count['programs_shortened']+=1
            count['arc_programs']+=1;count['arc_private']+=len(private);count['arc_public']+=len(examples)
            prompt='根据输入输出示例推断变换规律。\n--Training Examples--\n'
            for i,pair in enumerate(examples):
                prompt+=f"--Example {i}--\nINPUT:\n{json.dumps(pair['input'])}\nOUTPUT:\n{json.dumps(pair['output'])}\n"
            prompt+='--Test Input--\n'+json.dumps(m['test_input'])
            options=[(pp.build_arc_program_prompt(prompt),code),(pp.build_arc_grid_prompt(prompt),pp.grid_to_compact(r['answer']))]
        elif k=='math':
            for case in [dict(calc=m['calc'],answer=r['answer']),m['variant']]:
                z=sb.eval_math_calc(case['calc'])
                assert z['status']=='done' and abs(float(z['result'])-case['answer'])<1e-6
                count['math_verified_values']+=1
            prompt=r['prompt']
            options=[('[MATH]\n'+prompt,str(r['answer'])),(pp.build_math_calc_prompt(prompt),m['calc'])]
        else:
            if any(vd.normalize_entity(s) in gate.ex['picture_answers'] for s in r['aliases']+[r['answer']]):
                details['flags'].append('answer_blacklist');continue
            if any(x in picture_keys for x in [r['answer'],*r['aliases']]):details['flags'].append('previous_answer_new_image')
            options=[(pp.build_picture_prompt(r['prompt']),r['answer'])]
        for prompt,target in options:
            rec=row(k,g,prompt,target,image,source=r['source'],origin_id=rid,question_id=rid)
            if (prompt,target) not in existing and gate.add(rec,part):details['admitted'].append(rec['prefix'])
            else:details['flags'].append('guard_rejected_'+rec['prefix'])
        if part=='train' and details['admitted'] and k!='arc':
            probes.append(dict(id=rid,kind=k,prompt=options[-1][0],image=image))
gate.save()
report_all=dict(audit=count,by_item=report,groups=len(groups),images=len(seen))
(gate.out/'audit.json').write_text(json.dumps(report_all,ensure_ascii=False,indent=2),'utf8')
with tarfile.open(HERE/'extra_train.tgz','w:gz') as t:
    b=json.dumps(probes,ensure_ascii=False).encode()
    a=tarfile.TarInfo('requests.json');a.size=len(b);t.addfile(a,io.BytesIO(b))
    for r in probes:t.add(gate.out/r['image'],arcname=r['image'])
print(count)
print({k:d['flags'] for k,d in report.items() if d['flags']})
print(Counter((v['split'],i.split('_')[1]) for i,v in report.items() if v['admitted']))
