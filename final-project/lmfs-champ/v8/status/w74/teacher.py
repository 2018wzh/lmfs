import json, yaml,requests,datetime,hashlib,os,sys
from pathlib import Path
providers=yaml.safe_load((Path.home()/'.omp/agent/models.yml').read_text('utf8'))['providers']
a=sys.argv[1]=='astra'
d=providers['ljlvink' if a else 'ecnu']
model='gpt-6.3-astra' if a else 'ecnu-max'
url=d['baseUrl'].rstrip('/')+('/responses' if a else '/chat/completions')
assert url.startswith('https://ai.ljlvink.top/' if a else 'https://chat.ecnu.edu.cn/')
prompt="""为小学思维训练写中文题目模板。按下面顺序，各写两种自然不同的场景，严格沿用花括号变量，不给答案。只给十行题目。
排队从前数第{p}从后数第{q}问总人数。
钟敲{a}下用{t}秒等间隔，敲{b}下用几秒，均从第一声到最后一声。
{n}枚外观相同硬币恰有一枚偏轻，无砝码天平最坏至少称几次保证找出。
父亲比孩子大{d}岁，{t}年后年龄是孩子的{k}倍，求孩子现在几岁。
从0到{n}米每隔{s}米植树含两端，问树的棵数。"""
data=dict(model=model,input=prompt,max_output_tokens=1200) if a else dict(model=model,messages=[dict(role='user',content=prompt)],max_tokens=1200,thinking={'type':'disabled'})
L=Path('status/ecnu_ledger.json')
key='w74-'+model+'-'+hashlib.sha256(prompt.encode()).hexdigest()[:12]
def save(cost,state,**kw):
 old=L.read_bytes()
 l=json.loads(old)
 prev=l['calls'].get(key,{}).get('upper',0)
 assert prev or key not in l['calls']
 l['charged_upper']=round(l['charged_upper']+cost-prev,6)
 l['calls'][key]=dict(model=model,upper=cost,state=state,phase='w74',at=datetime.datetime.now().isoformat(),**kw)
 tmp=L.with_suffix('.w74.tmp')
 tmp.write_text(json.dumps(l,ensure_ascii=False,separators=(',',':')),encoding='utf8')
 assert old==L.read_bytes()
 os.replace(tmp,L)
assert key not in json.loads(L.read_bytes())['calls']
if not a:save(20,'reserved')
r=requests.post(url,headers={'Authorization':'Bearer '+d['apiKey']},json=data,timeout=90,allow_redirects=False)
print(model,r.status_code)
if r.ok:
 j=r.json()
 u=j['usage']
 if not a:
  i,o=u['prompt_tokens'],u['completion_tokens']
  c=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0)
  cost=round((i-.9*c+4*o)*300/1e6,6)
  save(cost,'success',inp=i,out=o,cached=c)
  print(cost)
 text=next(t['text'] for m in j['output'] for t in m.get('content',[]) if 'text' in t) if a else j['choices'][0]['message']['content']
 print(text)
elif not a:save(0 if r.status_code==429 else 20,str(r.status_code))
