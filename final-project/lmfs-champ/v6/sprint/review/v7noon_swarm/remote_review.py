"""Read-only Dev review helper. Only use with personally reviewed analysis code.
The suffix-specific files are Python snippets executed after PRELUDE, with working directory sprint7.
Remote stdout must consist of de-identified observations only. No files are written there.
"""
from pathlib import Path
import base64, json, os, re, subprocess, sys, zlib

ROOT = "/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7"
PRELUDE = """
from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
import json, re, sys, math
def ident(uid): return sha256(('v7-final-result/'+uid).encode()).hexdigest()[:12]
runs = {}
for tag,expect in zip(('z7ymbpick_a','z7ymbpick_b'),(
 '6cb6a512112f79478199dabb51928b72071b8f31f12ac805b5e0f16c4d21ed5d',
 'a1cd95c0e9d31928ef5df8a506a7bd4085089189aed016dcbe3939390a63ac41')):
    meta = json.loads((Path(tag)/'report.json').read_bytes())
    q = meta['summary']
    assert q['total']==448 and q['independent_total']==392 and q['snapshot']=='local_bank_sha256'
    assert not q['calib_requests'] and not q['locked_holdout_requests']
    data=(Path(tag)/'dev28/dev_v41_details.jsonl').read_bytes()
    assert sha256(data).hexdigest()==expect
    runs[tag]={ident(a['id']):a for a in map(json.loads,data.splitlines())}
    assert len(runs[tag])==448
a,b=runs.values()
assert a.keys()==b.keys()
def pairs(kind):
    return [(i,a[i],b[i]) for i in sorted(a) if a[i]['kind']==kind]
def ev(row,name):
    return [e['fields']for e in row['diagnostics'].get('z7',{}).get('events',[]) if e['event']==name]
"""
def read_only(src):
    script=(PRELUDE+"\n"+src).encode()
    blob=base64.b64encode(zlib.compress(script,9)).decode()
    cmd=f"cd {ROOT} && python3 -B - <<'PY'\nimport zlib,base64\nexec(zlib.decompress(base64.b64decode('{blob}')))\nPY"
    ssh=Path.home()/'.agents/skills/ssh-skill/scripts/ssh_execute.py'
    proc=subprocess.run([sys.executable,'-X','utf8',ssh.as_posix(),'target5090',cmd,'--timeout','75','--no-daemon'],capture_output=True,encoding='utf8',env=dict(os.environ,MSYS_NO_PATHCONV='1'))
    if not proc.stdout: raise RuntimeError('SSH skill returned no status')
    res=json.loads(proc.stdout)
    if not res.get('success'): raise RuntimeError(res.get('stderr','SSH failed')[:900])
    return res['stdout']
if __name__=='__main__':
    p=Path(sys.argv[1])
    assert re.fullmatch(r'[a-z0-9_]+\.py',p.name) and p.resolve().parent==Path(__file__).resolve().parent
    sys.stdout.write(read_only(p.read_text(encoding='utf-8-sig')))
