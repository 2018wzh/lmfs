import pathlib,yaml,httpx,glob,json
p=yaml.safe_load((pathlib.Path.home()/'.omp/agent/models.yml').read_text(encoding='utf8'))['providers']['ecnu']
assert p['baseUrl']=='https://chat.ecnu.edu.cn/open/api/v1'
client=httpx.Client(timeout=120)
def call(m,txt,img=None,n=256):
    content=txt if not img else [dict(type='image_url',image_url=dict(url=img)),dict(type='text',text=txt)]
    return client.post(p['baseUrl']+'/chat/completions',headers={'Authorization':'Bearer '+p['apiKey']},json=dict(model=m,temperature=0,max_tokens=n,messages=[dict(role='user',content=content)]))
if __name__=='__main__':
    c=json.load(open(glob.glob('benchmark/banks/*/cards.json')[0],encoding='utf8'))[2]
    for m in ['ecnu-max','ecnu-plus']:
        r=call(m,c['prompt'],c['image'])
        j=r.json()
        print(r.status_code,j.get('model'),j.get('usage'),str(j.get('choices',j.get('error')))[:200],flush=True)
