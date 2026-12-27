import json
from pathlib import Path
for m in ('ecnu-plus','ecnu-max'):
    p=Path(m+'-unified.jsonl')
    rows=[json.loads(line) for line in p.read_text(encoding='utf8').splitlines()]
    assert len(rows)==832
    old=p.with_name(m+'-unified-pre-picture-fix.jsonl')
    assert not old.exists()
    p.rename(old)
    with p.open('w',encoding='utf8') as f:
        for r in rows:
            if r['kind']!='picture':
                print(json.dumps(r,ensure_ascii=False),file=f)
