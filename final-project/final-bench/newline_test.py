import sys,os,json
from pathlib import Path
name=sys.argv[1]
raw=[json.loads(l) for l in Path(name+'.jsonl').read_text(encoding='utf8').splitlines()]
chosen={}
for r in raw:
    if not r['answer'] and r['kind'] in ('picture','riddle','object','math','cast'):
        chosen.setdefault(r['kind'],[])
        if len(chosen[r['kind']])<2:chosen[r['kind']].append(r['id'])
ids={i for a in chosen.values() for i in a}
src=Path('gpu.py').read_text()
src=src.replace("items=pending(name)","items=[t for t,c in cases() if t['id'] in "+repr(ids)+"]")
src=src.replace("+(['\\n'] if items[0]['kind'] in ('cast','riddle','object','math','picture') else [])","")
src=src.replace("open(name+'.jsonl'","open(name+'-no-newline-test.jsonl'")
src=src.replace("answer=a.strip(),tokens=len(ids)","answer=a.strip(),first_token=tok.decode(ids[:1],skip_special_tokens=False),tokens=len(ids)")
os.environ['BS']='1'
exec(compile(src,'newline_test','exec'))
