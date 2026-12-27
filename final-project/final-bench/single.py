from pathlib import Path
import sys,os
os.environ['BS']='1'
script=Path('gpu.py').read_text()
script=script.replace('items=pending(name)',"""items=[t for t,c in cases() if t['id'].startswith('01-')]""").replace("open(name+'.jsonl'","open(name+'.single.jsonl'")
exec(compile(script,'single_gpu','exec'))
