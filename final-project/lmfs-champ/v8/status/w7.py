import sys,time,subprocess,os,json,shutil
from pathlib import Path
tag=sys.argv[1]
seed=int(sys.argv[2])
g=int(sys.argv[3])
assert g in (4,5)
if g==5:
 while Path('/proc/488554').exists() or not list(Path('loras').glob('code_r*.zst')): time.sleep(3)
else: assert list(Path('loras').glob('math_r*.zst'))
for i in range(40):
 if int(subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.used','--format=csv,noheader,nounits']))<100:break
 time.sleep(2)
ad={k:k+'-v8' for k in ['poem','code','cast','math'] if tag.startswith('lora') and list(Path('loras').glob(k+'_r*.zst'))}
os.environ.update(V8_LORA_ROUTE=str(int(bool(ad))),V8_LORA_MAP=json.dumps(ad),V8_LORA_RANK='64',V8_LORA_MODULES=json.dumps({v:str(Path('loras',k).absolute()) for k,v in ad.items()}))
print(tag,seed,g,ad,flush=True)
src=Path('cross.py').read_text().replace("[(5,'b',6101),(4,'a',6102)]","[(g,'b' if g==5 else 'a',seed)]").replace("'cross_slot'","'w7'/tag").replace('18820','18930')
src=src.replace(' uuid,mem=',""" for item in ['contracts','serving','harness']:
  shutil.copytree(W/'runtime'/item,t/item,dirs_exist_ok=True)
 shutil.copyfile(W/'runtime/sprint_eval.py',t/'sprint_eval.py')
 (d/'v8.json').write_text(json.dumps({key:v for key,v in os.environ.items() if key.startswith('V8_')}))
 uuid,mem=""")
exec(src)
sys.exit(int((d/'exit').read_text()))
