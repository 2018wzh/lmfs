import random,json,base64,io,hashlib,csv,pathlib
from PIL import Image
root=pathlib.Path('full/benchmark')
if not root.exists():root=pathlib.Path('benchmark')
def b64(im):
    buf=io.BytesIO()
    im.save(buf,'PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
def decode(img):
    return Image.open(io.BytesIO(base64.b64decode(img.split(',')[1]))).convert('RGB')
def cases():
    with (root/'manifest.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==52
    for row in rows:
        bank=row['bank']
        data=(root/'banks'/bank/'cards.json').read_bytes()
        assert hashlib.sha256(data).hexdigest()==row['sha256']
        cards=json.loads(data)
        assert len(cards)==16
        for i,c in enumerate(cards,1):
            key=f'{bank}-{i:02}'
            k=c['kind']
            txt=c['prompt']
            img=None if k=='arc' else c['image']
            tiles=[]
            if k=='cast':
                a=random.Random(key).randint(1,9)
                tiles=[a,5 if a!=5 else 1]
                im=decode(img)
                w,h=im.size
                out=Image.new('RGB',im.size,'#142236')
                for t in tiles:
                    r,j=divmod(t-1,3)
                    box=(j*w//3,r*h//3,(j+1)*w//3,(r+1)*h//3)
                    out.paste(im.crop(box),box)
                img=b64(out)
                txt+='\n已完成选格，直接回答。'
            if k=='object':
                txt+='\n本次测试只猜一次，直接输出一个最可能的物品名称，不提问。'
            yield dict(id=key,kind=k,txt=txt,img=img,tiles=tiles,n=dict(arc=1536,code=768,poem=768,math=128).get(k,64)),c
def pending(name):
    path=pathlib.Path(name+'.jsonl')
    done={json.loads(l)['id'] for l in path.read_text(encoding='utf8').splitlines() if l} if path.exists() else set()
    return [t for t,c in cases() if t['id'] not in done]


