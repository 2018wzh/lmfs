"""Score the two prompted training arms in the same execution environment as V6."""
from train_gate import *
def compare():
    base={r['id']:r for r in read(V/'geometry/train.jsonl') if r['prefix']=='[CALC]'}
    assert len(base)==307
    labels={r['id']:r for r in read(D/'gepa_m1.jsonl')}
    assert labels.keys()==base.keys()
    tok=Tokenizer.from_file(str(V/'evidence/candidate_v5_B4E2/model/tokenizer.json'))
    outcomes=[Counter(),Counter()]
    valid=list()
    with SandboxPool(1) as sb:
        for key,query in base.items():
            assert query['meta']['split']=='train' and query['meta']['image_sha256']==labels[key]['image_sha256']
            for n in range(2):
                script=pp.strip_markdown_fences(labels[key].get('code'+str(n),'')).strip()
                reason=check_code(sb,script,tok,query['meta']['answer'])
                outcomes[n][reason or 'verified']+=1
                if not reason:valid.append(dict(origin_id=key,candidate=n,target=script))
    current={r['id'] for r in read(D/'calc_accepted.jsonl')}
    extra={r['origin_id'] for r in valid}
    output=dict(teacher_only=True,prompts=json.loads((D/'prompts_m1.json').read_text('utf8')),arms=outcomes,first=len(current),either=len(extra),new=len(extra-current),union=len(extra|current))
    print(output)
    (D/'prompt_report.json').write_text(json.dumps(output,indent=2)+'\n','utf8')
    (D/'short_math.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in valid),'utf8')
if __name__=='__main__':compare()
