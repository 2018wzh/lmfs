from w41prep import *
a=list(rows(out/'initial.jsonl'))
ok=dict(l.split() for l in (out/'ok.txt').read_text().splitlines())
assert set(ok)=={r['id'] for r in a}
b=[r for r in a if ok[r['id']]=='1']
assert len(b)>=1000
save('riddle_cot_v9.jsonl',b)
