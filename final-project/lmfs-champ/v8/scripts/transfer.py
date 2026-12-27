import os,sys,pathlib
os.environ['MSYS_NO_PATHCONV']='1'
sys.path.insert(0,(pathlib.Path.home()/'.agents/skills/ssh-skill/scripts/lib').as_posix())
from config_v3 import SSHConfigLoaderV3
c=SSHConfigLoaderV3().from_alias(sys.argv[1])
print(getattr(c,sys.argv[2])(*sys.argv[3:],timeout=8000,show_progress=False))
