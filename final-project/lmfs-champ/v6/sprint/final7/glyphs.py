"""Validate picture supervision with the originating artwork metadata and exact glyph templates."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from collections import Counter
from functools import lru_cache
import json,zipfile,hashlib,io
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
h=lambda b:hashlib.sha256(b).hexdigest()
@lru_cache(None)
def render(token,color):
    img=Image.new('RGB',(135,135),'white')
    draw=ImageDraw.Draw(img)
    draw.rounded_rectangle((0,0,134,134),18,fill='white',outline=color,width=3)
    face=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',76 if len(token)==1 else int(145/len(token)))
    draw.text((67,62),token,fill=color,anchor='mm',font=face)
    return img.crop((12,12,123,123)).tobytes()
def read_tokens(b,t,family):
    im=Image.open(io.BytesIO(b)).convert('RGB')
    assert im.size==(680,380)
    sub=dict(zip('一二三四五六七八九十百千万',list('123456789')+['10','100','1000','1万']))
    sub.update({'上':'↑','下':'↓','左':'←','右':'→','金':'Au'})
    words=[sub.get(v,v) for v in t]
    assert len(words)==4
    if family=='symbol':coords=[(115+150*k,190) for k in range(4)]
    elif np.all(np.asarray(im)[31,160,:]<239):coords=[(160,98),(515,98),(160,275),(515,275)]
    else:
        coords=[]
        for x in (106,261,416,571):
            colors=np.array(im)[:,x,:].min(axis=1)
            y=int(np.where(colors<100)[0][0])+67
            coords.append((x,y))
    result=[]
    for x,y in coords:
        color=im.getpixel((x,y-67))
        image=im.crop((x-55,y-55,x+56,y+56)).tobytes()
        matches=[token for token in sorted(set(words)) if render(token,color)==image]
        if len(matches)!=1:return None
        result.append(matches[0])
    if Counter(result)!=Counter(words):return None
    if family=='symbol'and result!=words:return None
    return ' '.join(result)
def main():
    assert h((ROOT/'v5/pictures.py').read_bytes())=='dc8e59bc1da00c6e82294ee770a6ae0c36b2a937b2c2f9c506391a1c97f76167'
    spec=(ROOT/'datasets/v4_raw/v4_picture_specs.json').read_bytes()
    assert h(spec)=='6dac0aca3f89d80844652fe092f4942187ec23b2280b0b6e35294ff3b37fd21e'
    spec={r['image_sha256']:r for r in json.loads(spec)}
    checks={};c=Counter()
    with zipfile.ZipFile(D/'picture_train.zip')as z:
        for r in map(json.loads,(D/'picture_refs.jsonl').read_bytes().splitlines()):
            b=z.read('images/'+r['id']+'.png')
            assert h(b)==r['sha']and r['split']=='train'
            f=r['family']
            if r['source']=='v5_original':
                try:ev=read_tokens(b,r['reference'],f)
                except (IndexError,ValueError):ev=None
                method='exact_rendered_glyphs'
            else:
                t=spec[r['sha']]
                assert t['ans']==r['reference'] and t['archetype']==f
                m=t['raw_spec'];method='verified_artwork_spec'
                keys={'city_compass_puzzle':('dir','clue'),'number_equation_idiom':('display','sub'),
                    'xiehouyu_panel':('front',),'layout_typo_idiom':('text_top','text_bot')}[f]
                ev=' '.join(str(m[k])for k in keys if m[k]).strip()
            if ev and r['reference'] not in ev:
                checks[r['id']]=dict(evidence=ev,method=method,family=f)
                c[f]+=1
            else:c['unknown']+=1
    print(c)
    (D/'picture_evidence.json').write_text(json.dumps(checks,ensure_ascii=False),'utf8')
if __name__=='__main__':main()
