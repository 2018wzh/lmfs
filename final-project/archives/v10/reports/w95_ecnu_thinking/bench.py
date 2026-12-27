from measure import *
def run(model):
 for tag in (['on'] if model=='ecnu-max' else ['low','high']):
  params=dict(max_tokens=4096,thinking={'type':'enabled'}) if tag=='on' else dict(max_tokens=4096,enable_thinking=True,reasoning_effort=tag)
  path=Path(model+'-'+tag+'.jsonl');path.touch()
  for attempt in range(3):
   done={json.loads(l)['id'] for l in path.read_text('utf8').splitlines()}
   if len(done)==392:break
   with cf.ThreadPoolExecutor(models[model]) as pool:
    jobs=[pool.submit(ask,model,i,tag,params) for i in q if i not in done]
    for j in jobs:j.result()
with cf.ThreadPoolExecutor(2) as pool:list(pool.map(run,models))
