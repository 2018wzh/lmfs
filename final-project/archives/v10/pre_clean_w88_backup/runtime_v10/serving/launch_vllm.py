from pathlib import Path
import shlex,subprocess
R=Path('/ai/lmfs2026/gjzwzh/v8')
MODEL=str(R/'base_mb')
TEMPLATE=R/'runtime_v9_clean/serving/raw_image_template.jinja'
def command(*a):
 return shlex.split((R/'start_v9_clean_server.sh').read_text().splitlines()[-1].replace('$PWD',str(R)).replace('$port','28635'))[1:]
def gpu_mib():
 return int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits']))
class Server:
 startup_s=None
 def __init__(self,*a):pass
 async def __aenter__(self):return self
 async def __aexit__(self,*a):pass
