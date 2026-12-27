from pathlib import Path
import sys, os
from unified_prompts import reinforce
name = sys.argv[1]
single = '--single' in sys.argv
suffix = '-unified-single' if single else '-unified'
if single:
    os.environ['BS'] = '1'
script = Path('gpu.py').read_text(encoding='utf-8-sig')
start = script.index(',stop_strings=')
end = script.index(',tokenizer=tok)', start)+len(',tokenizer=tok')
script = script[:start]+script[end:]
script = script.replace("'/data/lmfs2026/base-models/'", "os.environ.get('LMFS_BASE_MODELS', '/data/lmfs2026/base-models')+'/'")
script = script.replace('items=pending(name)', 'items=[reinforce(x) for x in pending(name+suffix) if not single or x["id"].startswith("01-")]')
script = script.replace("open(name+'.jsonl'", "open(name+suffix+'.jsonl'")
exec(compile(script,'gpu_unified','exec'))

