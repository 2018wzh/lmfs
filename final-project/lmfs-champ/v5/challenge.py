"""Independent code solution generation. Only public training descriptions are supplied."""
import concurrent.futures,urllib.request,json,time,pathlib
p=pathlib.Path('challenge_answers.jsonl')
done={r['id'] for r in map(json.loads,p.open())} if p.exists() else set()
def generate(r):
 body=dict(model="qwen4-35b-a3b",temperature=.35,max_tokens=650,chat_template_kwargs={"enable_thinking":False},messages=[{"role":"user","content":r['prompt']+"\nOnly return the requested Python function. No explanation. Prefer a simple implementation and check the edge conditions."}])
 for i in range(3):
  try:
   q=urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",json.dumps(body).encode(),{'Content-Type':'application/json'})
   c=json.load(urllib.request.urlopen(q,timeout=90))['choices'][0]
   return dict(id=r['id'],code=c['message']['content'],finish=c['finish_reason'])
  except Exception:
   if i==2:raise
   time.sleep(3)
with concurrent.futures.ThreadPoolExecutor(4) as pool,p.open('a') as f:
 for i,r in enumerate(pool.map(generate,[r for r in map(json.loads,open('challenge.jsonl')) if r['id'] not in done]),1):
  print(json.dumps(r),file=f,flush=True)
  if i%25==0:print(i,flush=True)
print("done")
