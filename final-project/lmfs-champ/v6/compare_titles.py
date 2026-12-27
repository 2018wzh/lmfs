"""Canonical six-character diagnostic. Generated answers never replace the public source."""
from train_gate import pp,read,D,Counter,json
p=D/'pools/p305'
gold={r['id']:r for r in json.loads((p/'cue_labels.json').read_text('utf8'))}
teacher={r['id']:r for r in read(p/'title_output.jsonl')}
trial=read(p/'title_compare.jsonl')
assert len(trial)==2135 and set(gold)==set(teacher)=={r['id'] for r in trial}
counts=Counter()
poems=set()
for r in trial:
    rid=r['id']
    label=gold[rid]['first']
    h=teacher[rid].get('title','').strip().split('\n')[0].strip('《》 ')
    if r.get('error'):
        counts['io_error']+=1
        continue
    d=pp.strip_non_cjk(r['direct'].get('text',''))[:6]==label
    can='with_guess' in r
    w=pp.strip_non_cjk(r.get('with_guess',{}).get('text',''))[:6]==label if can else d
    counts['total']+=1
    counts['direct']+=int(d)
    counts['stopped']+=int(r['direct']['finish']=='stop')
    counts['valid_guesses']+=int(can)
    counts['guessed_or_direct']+=int(w)
    counts['rescues']+=int(not d and w)
    counts['regressions']+=int(d and not w)
    counts['exact_name_then_prefix']+=int(can and h==gold[rid]['title'] and w)
    if w:poems.add(gold[rid]['group'])
counts['groups_with_at_least_one_correct_prefix']=len(poems)
meta=dict(corpus='public305_training_only',interpretation='Teacher, first six characters of line one. Not whole poem accuracy.',counts=counts)
print(meta)
(p/'teacher_compare.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n','utf8')
