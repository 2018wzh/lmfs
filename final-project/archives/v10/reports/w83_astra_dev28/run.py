import subprocess as sp,json,pathlib,time
from pathlib import Path
import sys
sys.path.insert(0,str(Path('../../runtime_v10').resolve()))
from contracts.build_split_manifest import read_cards
m=json.loads(Path('../../../contracts/split_manifest.json').read_text())
cmd=['codex','exec','--skip-git-repo-check','--ignore-user-config','--ephemeral','--json','-s','read-only','-m','gpt-6.3-astra','--effort','low','-c','mcp_servers={}','-c','features.shell_tool=false','-c','web_search="disabled"','-c','features.multi_agent=false','-c','project_doc_max_bytes=0','-']
import tempfile,base64,concurrent.futures as cf,collections
def cards():
 for b in m['splits']['dev']:
  for j,c in enumerate(read_cards(Path('../../../../final-bench/full/benchmark/banks')/b/'cards.json',m['bank_sha256'][b]),1):
   if c['kind']!='object': yield f'bank-{b}-{j:02}',c
def ask(i,k,p,img):
 with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as wd:
  args=cmd[:-1].copy()
  if img:
   f=Path(wd)/'image.png';f.write_bytes(base64.b64decode(img.split(',',1)[1]))
   args+=['-i',str(f)]
  t=time.monotonic();a='';s='error';tid=''
  try:
   r=sp.run(args+['-'],input=p.encode(),cwd=wd,capture_output=True,timeout=45)
   events=[json.loads(l) for l in r.stdout.splitlines() if l]
   tid=events[0].get('thread_id','') if events else ''
   items=[e['item'] for e in events if 'item' in e]
   if any(x['type'] not in ('agent_message','reasoning') for x in items): s='tool_rejected'
   elif r.returncode==0 and events[-1]['type']=='turn.completed':
    a=next((x['text'].strip() for x in reversed(items) if x['type']=='agent_message' and x.get('phase')!='commentary'),'')
    s='ok' if a else 'empty'
   else:print(i,r.stdout.decode(errors='replace')[-180:],flush=True)
  except sp.TimeoutExpired:s='timeout'
  except Exception as ex:print(i,type(ex).__name__,flush=True)
  return dict(id=i,kind=k,answer=a,seconds=time.monotonic()-t,status=s,thread=tid)
if __name__=='__main__':
 q=list(cards());assert len(dict(q))==392 and sorted(collections.Counter(c['kind'] for i,c in q).values())==[56]*7
 path=Path('checkpoint.jsonl');done={json.loads(l)['id'] for l in path.read_text(encoding='utf8').splitlines()}
 with cf.ThreadPoolExecutor(8) as pool,path.open('a',encoding='utf8') as out:
  jobs=[pool.submit(ask,i,c['kind'],c['prompt'],c['image']) for i,c in q if i not in done]
  for n,j in enumerate(cf.as_completed(jobs),1):
   row=j.result();print(json.dumps(row,ensure_ascii=False),file=out,flush=True)
   if n%25==0 or row['status']!='ok':print(n,row['id'],row['status'],flush=True)
