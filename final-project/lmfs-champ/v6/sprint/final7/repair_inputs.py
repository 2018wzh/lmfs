"""Training-only repair trial. Neither test outputs nor solution code are sent as feedback."""
from grade_aux import src,pp,arc,safe,h,D,SandboxPool
import json,random,collections
def main():
    refs=src()
    examples={x['id']:x for x in json.loads((D/'aux_prompts.json').read_bytes())}
    teacher=D/'aux_predictions.jsonl'
    assert h(teacher.read_bytes())=='774c82cee17cfdd40874de4e69023f5ce03b7560f45f7e846810648e2fd00ce1'
    items=[]
    with SandboxPool(1)as pool:
        for row in map(json.loads,teacher.read_bytes().splitlines()):
            k=row['task']
            if k=='PROGRAM' and row['arm']=='think':pass
            elif k=='CODE'and row['arm']=='plain':pass
            else:continue
            uid=row['id']
            rec=refs[uid]
            assert rec['kind']in ('arc','code') and rec['meta']['split']=='train'
            body=pp.strip_markdown_fences(row['answer']).strip()
            if row.get('finish')!='stop':issue='truncated'
            elif not safe(body):issue='invalid'
            elif k=='PROGRAM':
                pairs,test=arc(rec)
                score=pool.run_arc_program(body,pairs,test,timeout_s=1.3)
                if score.get('status')=='done'and score['passed']==len(pairs):issue='pass'
                elif type(score.get('first_failure')) is int:issue='first_mismatch_'+str(1+score['first_failure'])
                else:issue='runtime'
            else:
                labels=rec['meta']['tests']
                score=pool.verify_code(body,labels,1.5)
                issue='pass'if score.get('passed')==len(labels)else 'tests_failed'
            t=examples[uid]
            assert not t['im']
            items.append(dict(id=uid,task=k,prompt=t['prompt'],draft=row['answer'],feedback=issue))
    assert len(items)==149
    random.Random(9512).shuffle(items)
    data=json.dumps(items,separators=(',',':'),ensure_ascii=False).encode()
    (D/'repair_inputs.json').write_bytes(data)
    print(h(data),collections.Counter((r['task'],r['feedback'])for r in items))
if __name__=='__main__':main()
