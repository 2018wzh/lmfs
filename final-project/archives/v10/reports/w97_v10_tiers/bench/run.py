from pathlib import Path
import hashlib
import serving.launch_vllm as launcher
p=Path('entry.py').resolve()
assert hashlib.sha256(p.read_bytes()).hexdigest()=='e6f97335af4a8e012d6cdc24b0323a2eff804d550ffbd5e76734ae8b634f81a2'
exec(compile(Path('serving/launch_vllm.py').read_text().replace('v9_clean','v10'),'launch_vllm.py','exec'),vars(launcher))
__file__=str(p)
exec(compile(p.read_text().replace('        sink,key=events.begin_local()', '        s.own_answer_turn=True; assert not s.opponent_active; sink,key=events.begin_local()').replace('0a804d5648cae2dc8429df2682b38631ef6207494ed1f31c8b8a2de7f2362473','931cdb899498cc2c52a4ac856faa22122ed77180a389b97f6070b49c6cdc932b'),str(p),'exec'))
