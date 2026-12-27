set -eu
date -Is
docker inspect -f '{{.Id}} {{.State.Running}} {{.Config.Image}}' qengine
test "$(docker inspect -f '{{.Id}}' qengine)" = "3c81c32bc46d2a093cc55a25ae107efce189551cb42a4697fc01d3479c13c021"
exec 7>../../teacher.lock
flock -n 7
python3 -B - <<'PY'
import urllib.request,json,base64,zlib,struct
u=urllib.request.build_opener(urllib.request.ProxyHandler({}));root='http://127.0.0.1:18080'
assert json.load(u.open(root+'/health',timeout=5))['status']=='ok'
model=json.load(u.open(root+'/v1/models',timeout=5))['data'][0]
print(model['id'],model['input_modalities'])
assert model['id']=='qwen4-35b-a3b' and 'image' in model['input_modalities']
def block(key,b):
 return struct.pack('>I',len(b))+key+b+struct.pack('>I',zlib.crc32(key+b))
p=b'\x89PNG\r\n\x1a\n'+block(b'IHDR',struct.pack('>2I5B',224,224,8,2,0,0,0))+block(b'IDAT',zlib.compress((b'\0'+b'\xff\x00\x00'*224)*224))+block(b'IEND',b'')
for name,check,expected in [('text','Output only the decimal digits of 11 + 6.','17'),('image',[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(p).decode()}},{'type':'text','text':'What is the solid color? Answer one English word.'}],'red')]:
 d=dict(model=model['id'],messages=[dict(role='user',content=check)],temperature=0,max_tokens=12,chat_template_kwargs={'enable_thinking':False},reasoning={'exclude':True})
 r=json.load(u.open(urllib.request.Request(root+'/v1/chat/completions',json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=55))
 s=r['choices'][0]
 ok=expected in s['message']['content'].lower()
 print(name,ok,s['finish_reason'],r['usage']['completion_tokens'])
 assert ok and s['finish_reason']=='stop'
print('service verified')
PY
date -Is
