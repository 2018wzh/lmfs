import os,sys,time,json,pathlib,hashlib
root=pathlib.Path(__file__).resolve().parents[1]
os.environ['MSYS_NO_PATHCONV']='1'
sys.path.insert(0,(pathlib.Path.home()/'.agents/skills/ssh-skill/scripts/lib').as_posix())
from config_v3 import SSHConfigLoaderV3
client=SSHConfigLoaderV3().from_alias('L40-via-wzh110')
d='/sata/public/zhw/lmfs-v8/base_mb_adapter/'
rows=json.loads((root/'status/mb_source.json').read_text(encoding='utf-8-sig'))['stdout'].splitlines()
for line in reversed(rows):
    sha,name=line.split()
    p=root/'tmp_mb'/pathlib.Path(name).name
    for i in range(550):
        try:
            with p.open('rb') as h: actual=hashlib.file_digest(h,'sha256').hexdigest()
            if actual==sha:break
        except PermissionError:pass
        if p.suffix!='.zst':raise RuntimeError(p)
        time.sleep(15)
    else:raise TimeoutError(p)
    print('verified local',p.name,flush=True)
    r=client.upload(p.as_posix(),d+p.name,timeout=2400,show_progress=False)
    if not r.success:raise RuntimeError(r.stderr)
    r=client.execute('sha256sum '+d+p.name)
    if not r.success or r.stdout.split()[0]!=sha:raise RuntimeError(p)
    print('verified L40',p.name,flush=True)
