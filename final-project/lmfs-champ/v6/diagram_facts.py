"""Offline label checks for the synthetic math diagrams; no teacher labels used for grading."""
from train_gate import read,D,V,pp,sha,Counter,Tokenizer,SandboxPool,same,check_code,ast,re,json
from collections import defaultdict
from PIL import Image

def ground(r):
    family=r['meta']['family'];node=ast.parse(r['target']).body[0]
    if family in ('stack','route'):return ast.literal_eval(node.value)
    if family=='angular':
        expr=node.value
        v=[expr.left.right.value,expr.right.value]
        v.insert(int(r['meta']['group_id'].split(':')[-1])%3,-1)
        # The renderer advances counterclockwise, from the rightmost ray to
        # the leftmost. The teacher is asked to transcribe left to right.
        return v[::-1]
    if family=='percent':
        h,w=map(int,re.search(r'/\((\d+)\*(\d+)\)',r['target']).groups())
        size=min(49,255//h,433//w)
        with Image.open(D/'diagrams'/r['image']) as im:
            g=[[int(im.getpixel((round(250+(j+.5-w/2)*size),round(165+(i+.5-h/2)*size)))==(62,144,210)) for j in range(w)] for i in range(h)]
        assert same(sum(map(sum,g))*100/(w*h),r['meta']['answer'])
        return g
    raise KeyError(family)

def grade():
    base=D/'diagrams'
    records=read(base/'records.jsonl')
    labels={r['id']:r for r in read(D/'diagram_q4.jsonl')}
    assert len(records)==len(labels)==308
    tok=Tokenizer.from_file(str(V/'evidence/candidate_v5_B4E2/model/tokenizer.json'))
    outcomes=defaultdict(Counter)
    groups=defaultdict(list)
    rows=[]
    with SandboxPool(1) as sb:
        for r in records:
            x=labels[r['id']]
            meta=r['meta'];kind=meta['family']
            assert sha(base/r['image'])==x['image_sha256']==meta['image_sha256'] and meta['split']=='train'
            answer=meta['answer']
            facts=ground(r)
            try:readout=json.loads(pp.strip_markdown_fences(x.get('facts','')))
            except ValueError:readout=None
            code=pp.strip_markdown_fences(x.get('script') or '').strip()
            direct=same(x.get('direct','').strip().rstrip('%'),answer)
            status=check_code(sb,code,tok,answer)
            consistent=(readout==facts)
            candidate=direct or status is None
            outcomes[kind].update(n=1,exact_facts=int(consistent),direct=int(direct),script=int(status is None),either=int(candidate),
                direct_empty=int(not x.get('direct')),script_empty=int(not x.get('script')))
            groups[meta['group_id']].append((direct,status is None,consistent))
            rows.append(dict(id=r['id'],facts=facts,teacher_facts_ok=consistent,answer_ok=direct,program_ok=status is None))
    for family,counts in outcomes.items():
        for j in range(3):
            counts[['paired_direct','paired_script','paired_facts'][j]]=sum(all(v[j] for v in g) for k,g in groups.items() if k.startswith('v6diagram:'+family+':'))
    assert len(groups)==154 and all(len(v)==2 for v in groups.values())
    (base/'teacher_analysis.json').write_text(json.dumps(outcomes,indent=2)+'\n','utf8')
    (base/'facts.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows),'utf8')
    print(dict(outcomes))
if __name__=='__main__':grade()
