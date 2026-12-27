import subprocess as sp,json,pathlib,time
p=json.loads('null')
from pathlib import Path
import sys
sys.path.insert(0,str(Path('../../runtime_v10').resolve()))
from contracts.build_split_manifest import read_cards
m=json.loads(Path('../../../contracts/split_manifest.json').read_text())
c=read_cards(Path('../../../../final-bench/full/benchmark/banks/01/cards.json'),m['bank_sha256']['01'])[6]
cmd=['codex','exec','--skip-git-repo-check','--ignore-user-config','--ephemeral','--json','-s','read-only','-m','gpt-6.3-astra','--effort','low','-c','mcp_servers={}','-c','features.shell_tool=false','-c','web_search="disabled"','-c','features.multi_agent=false','-c','project_doc_max_bytes=0','-']
t=time.monotonic()
r=sp.run(cmd,input=c['prompt'].encode(),capture_output=True,timeout=45)
print(time.monotonic()-t,r.returncode,r.stdout.decode()[-800:],r.stderr.decode()[-450:])
