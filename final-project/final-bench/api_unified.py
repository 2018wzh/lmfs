from pathlib import Path
import sys
from unified_prompts import reinforce
name=sys.argv[1]
script=Path('remote.py').read_text(encoding='utf-8-sig')
script=script.replace('items=pending(name)', 'items=[reinforce(x) for x in pending(name+"-unified")]')
script=script.replace("open(name+'.jsonl'", "open(name+'-unified.jsonl'")
exec(compile(script,'api_unified','exec'))
