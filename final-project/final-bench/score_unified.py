from pathlib import Path
from cases import cases
import json
MODELS = ('Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus','ecnu-max')
expected = {t['id']: t['kind'] for t, _ in cases()}
for name in MODELS:
    rows = [json.loads(line) for line in Path(name+'-unified.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(rows) == len(expected) and {r['id']:r['kind'] for r in rows} == expected, name
script = Path('score.py').read_text(encoding='utf-8-sig')
script = script.replace("D(name+'.jsonl')","D(name+'-unified.jsonl')")
script = script.replace("csvout('summary',summary);csvout('details',detail)", "csvout('summary-unified-strict',summary);csvout('details-unified-strict',detail)")
exec(compile(script,'score_unified','exec'))
