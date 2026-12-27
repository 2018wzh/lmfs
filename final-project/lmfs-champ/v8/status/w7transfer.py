import os,sys,time,json,hashlib
from pathlib import Path
os.environ['MSYS_NO_PATHCONV']='1'
sys.path.insert(0,(Path.home()/'.agents/skills/ssh-skill/scripts/lib').as_posix())
from config_v3 import SSHConfigLoaderV3
a,b=[SSHConfigLoaderV3().from_alias(i) for i in ['target5090','L40-via-wzh110']]
src='/data/lmfs2026/wzhgjz/final_project/v8_work/loras/'
dst='/sata/public/zhw/lmfs-v8/loras/'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
mb=next(Path('tmp_mb').glob('*.zst'))
while mb.stat().st_size<379980414:time.sleep(5)
assert sha(mb)=='67fbe10bc8f6b46d5913e556adee7e5d9b20e6eed23a1034cb19fda8c6640c0e'
for k in ['code','poem','cast','math']:
 while True:
  r=a.execute('ls '+src+k+'_r*_bf16.safetensors.zst')
  if r.success:break
  time.sleep(30)
 base=Path(r.stdout.strip()).name.split('.')[0]
 for ext in ['.safetensors.zst','.json','.adapter_config.json']:
  name=base+ext
  p=Path('loras_from_5090',name)
  if k=='poem':
   while not p.exists() and time.localtime().tm_hour<21:time.sleep(5)
  h=a.execute('sha256sum '+src+name).stdout.split()[0]
  for i in range(3):
   if p.exists() and sha(p)==h:break
   print('download',name,flush=True)
   r=a.download(src+name,p.absolute().as_posix(),timeout=7000,show_progress=False)
  assert sha(p)==h
  for i in range(3):
   print('upload',name,flush=True)
   r=b.upload(p.absolute().as_posix(),dst+name,timeout=3000,show_progress=False)
   if r.success and b.execute('sha256sum '+dst+name).stdout.split()[0]==h:break
  else:raise RuntimeError(name)
  print('verified',name,h,flush=True)

