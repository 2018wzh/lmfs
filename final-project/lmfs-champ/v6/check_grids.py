"""Training-only comparison of independent grid, program and hypothesis-then-program Qwen4 routes."""
import json,re
from train_gate import read,sha,pp,D,V,Counter,SandboxPool,Checks
assert sha(V/'train.jsonl')=='d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301'
records=read(V/'train.jsonl')
tasks={r['id']:r for r in records if r['prefix']=='[PROGRAM]'}
gold={r['id'].removesuffix('_grid'):pp.compact_to_grid(r['target']) for r in records if r['prefix']=='[GRID]'}
answers={r['id']:r for r in read(D/'arc_grids.jsonl')}
assert len(tasks)==480 and tasks.keys()==answers.keys()
correct=set()
checks=Checks()
cnt=Counter()
generated=[]
with SandboxPool(1) as sb:
    for key,r in tasks.items():
        grids=[pp.compact_to_grid(v) for v in re.findall(r'(?:输入|输出)：\s*([0-9]+(?:\n[0-9]+)*)',r['prompt'])]
        assert len(grids)==r['meta']['n_train_pairs']*2+1
        pairs=list(zip(grids[:-1:2],grids[1:-1:2]))
        test=grids[-1]
        ref=sb.run_arc_program(r['target'],pairs,test,1)
        if ref.get('status')!='done' or ref.get('passed')!=len(pairs):
            cnt['bad_reference']+=1;continue
        expected=ref['test_output']
        if key in gold and expected!=gold[key]:
            cnt['inconsistent_reference']+=1;continue
        a=answers[key]
        if a.get('finish')!='stop':cnt['overlength']+=1;continue
        try:pred=pp.compact_to_grid(pp.strip_markdown_fences(a.get('grid') or '').strip())
        except (ValueError,TypeError):cnt['invalid_grid']+=1;continue
        if pred!=expected:
            cnt['wrong']+=1;continue
        correct.add(key);cnt['correct']+=1
        prompt='根据输入输出示例推断变换规律。\n--Training Examples--\n'
        for i,(x,y) in enumerate(pairs):
            prompt+=f'--Example {i}--\nINPUT:\n{json.dumps(x)}\nOUTPUT:\n{json.dumps(y)}\n'
        prompt+='--Test Input--\n'+json.dumps(test)
        row=dict(r,id='grid6_'+key,prefix='[GRID]',prompt=pp.build_arc_grid_prompt(prompt),
            target=pp.grid_to_compact(expected),meta=dict(group_id='arc:'+r['meta']['family'],split='train',source='q4_verified_grid',origin_id=key))
        if row['target'].replace('\n','') not in checks.ex['arc_grids'] and checks.admit(row,D):generated.append(row)
blind,twostep=[{r['meta']['origin_id'] for r in read(D/f)} for f in ('arc_blind_ok.jsonl','arc_twostep_ok.jsonl')]
report=dict(grid=cnt,one_step_verified=len(blind),two_step_verified=len(twostep),direct_or_program=len(correct|blind|twostep),
            two_step_unique=len(twostep-blind-correct),verified_grid_records=len(generated))
(D/'grid_report.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
(D/'grid_valid.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in generated),'utf8')
print(report)
