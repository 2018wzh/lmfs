"""Teacher diagnostics for the distinct known-corpus arm. No evaluation prompts or retrieval."""
from train_gate import *
root=D/'pools/p305'
source=read(root/'train.jsonl')
labels={x['id']:x for x in json.loads((root/'cue_labels.json').read_text('utf8'))}
items=read(root/'title_output.jsonl')
assert len(labels)==len(items)==2135 and set(labels)=={x['id'] for x in items}
counts=Counter()
cov={s:set() for s in ('title','first','both')}
for x in items:
    y=labels[x['id']]
    name=pp.strip_non_cjk(x.get('title') or '')
    start=pp.strip_non_cjk(x.get('first') or '')
    title=name==y['title']; first=start==y['first']
    counts.update(n=1,exact_title=int(title),exact_first6=int(first),both=int(title and first),
                  incomplete_title=int(not name),incomplete_first=int(not start))
    if title:cov['title'].add(y['group'])
    if first:cov['first'].add(y['group'])
    if first and title:cov['both'].add(y['group'])
report=dict(teacher_only=True,split='public305_train_cues',by_cue=counts,groups_with_one_success={k:len(v) for k,v in cov.items()})
print(report)
(root/'teacher_report.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
