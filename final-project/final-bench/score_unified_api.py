from pathlib import Path
s=Path('score.py').read_text(encoding='utf-8-sig')
s=s.replace("('Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus','ecnu-max')","('ecnu-plus','ecnu-max')")
s=s.replace("D(name+'.jsonl')","D(name+'-unified.jsonl')")
s=s.replace("csvout('summary',summary);csvout('details',detail)","csvout('summary-unified-api',summary);csvout('details-unified-api',detail)")
exec(compile(s,'score_api','exec'))
