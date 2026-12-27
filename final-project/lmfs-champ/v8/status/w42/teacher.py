import json,urllib.request,concurrent.futures as cf,time,os
url='http://127.0.0.1:18080/v1/chat/completions'
def solve(x):
 q=x['prompt']+'\nStudent draft:\n'+x['draft']
 if x['ok']:
  q+='\nThis draft is verified correct. Reproduce the exact draft character for character. Code only, no markdown.'
 else:
  q+='\nIncorrect draft. Verified reference (including any diagram data):\n'+x['target']+'\nCorrect the draft. Return compact executable Python only, no markdown, no commentary. End with a numeric expression or result assignment.'
 d=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=q)],temperature=0,logprobs=True,top_logprobs=5,thinking_budget=0,chat_template_kwargs={'enable_thinking':False},max_tokens=150)
 for i in range(3):
  try:
   req=urllib.request.Request(url,json.dumps(d).encode(),{'Content-Type':'application/json'})
   with urllib.request.urlopen(req,timeout=90) as r:c=json.load(r)['choices'][0]
   a=c['logprobs']['content']
   return [x['id'],c['message']['content'],[[z['token'],[[v['token'],round(v['logprob'],7)] for v in z['top_logprobs']]] for z in a]]
  except Exception as e:print(type(e).__name__,flush=True);time.sleep(1)
done={json.loads(l)[0] for l in open('answers.jsonl')} if os.path.exists('answers.jsonl') else set()
with cf.ThreadPoolExecutor(4) as pool,open('answers.jsonl','a') as f:
 for y in pool.map(solve,(x for x in map(json.loads,open('checked.jsonl')) if x['id'] not in done)):
  if y:print(json.dumps(y,ensure_ascii=False,separators=(',',':')),file=f,flush=True)
