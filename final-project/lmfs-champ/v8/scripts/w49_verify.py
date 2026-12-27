from w44lib import *
import re
xl=list(rows(dest/'v9_gpt_arc_xl.jsonl'))
old=list(rows(dest/'v9_gpt_arc_cot.jsonl'))
def parse(r):
    return [[[int(x) for x in line] for line in block.splitlines()] for block in re.findall(r'(?m)^(?:[0-9]+\n)+',r['prompt']+'\n')]
seen=set()
for r in old+xl:
    grids=parse(r)
    assert len(grids)==7
    for x in grids[::2]:
        if 'd4' in r['meta']:assert dump(x) not in seen
        seen.add(dump(x))
stats=Counter()
for r in xl:
    grids=parse(r)+[r['meta']['test_output']]
    f=run(r['target'])['transform']
    for x,y in zip(grids[::2],grids[1::2]):
        assert f(x)==y
    stats[len(set(map(dump,grids[1::2])))]+=1
assert not stats[1]
print(len(xl)*4,len(seen),stats,len(set(r['target'] for r in xl)))
print(Counter(r['meta']['d4'] for r in xl))
print(check_file_leakage('xl',xl,idx)['bank52_leakage_hits'])

