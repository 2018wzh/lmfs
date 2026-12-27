"""Additional preselected, diagnostic-only positive controls for the early-exit rule.
No card files. Every pair has the same layout family and a different truth.
"""
from pathlib import Path
import sys,random,json,io,zipfile,hashlib
from fractions import Fraction
from collections import Counter
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent/'transfer_math'),str(D.parent)]
import generate as g
from study_pool import gate
from short_math.build import execute
def h(b):return hashlib.sha256(b).hexdigest()
def make(i,k,a,b):
    padding=64
    scale=22+(i%4)
    w,h0=a*scale,b*scale
    im=Image.new('RGB',(w+2*padding,h0+2*padding),['#fcf8e6','#f7fcfd','#ffffff','#f7f5fc'][i%4])
    d=ImageDraw.Draw(im)
    color=['#1164a4','#285561','#294584','#11443b'][i%4]
    face=ImageFont.truetype('C:/Windows/Fonts/'+['georgia.ttf','arialbd.ttf','verdana.ttf','tahoma.ttf'][(i//2)%4],27)
    x=y=padding
    if k in ('area','perimeter','triangle'):
        poly=[(x,y+h0),(x+w,y+h0),(x+w,y)]+([]if k=='triangle' else [(x,y)])
        d.polygon(poly,fill='#cce1f5',outline=color,width=3)
        if k=='triangle':
            d.line(((x+w-14,y+h0),(x+w-14,y+h0-14),(x+w,y+h0-14)),fill=color,width=2)
            label='right triangle'
            question='What is the area of this right triangle in square units?'
            code=f'base={a}\nheight={b}\nresult=base*height/2'
            val=Fraction(abs(sum(poly[j][0]*poly[(j+1)%3][1]-poly[(j+1)%3][0]*poly[j][1]for j in range(3))),2*scale*scale)
        else:
            question='What is the '+('area of this rectangle in square units?' if k=='area' else 'perimeter of the rectangle in units?')
            code=f'w={a}\nh={b}\nresult='+('w*h'if k=='area'else '2*(w+h)')
            val=(w*h0//scale**2 if k=='area'else sum(abs(q[0]-p[0])+abs(q[1]-p[1])for p,q in zip(poly,poly[1:]+poly[:1]))//scale)
        d.text((x+w//2,y+h0+29),str(a),'#162330',anchor='mm',font=face)
        d.text((x+w+29,y+h0//2),str(b),'#162330',anchor='mm',font=face)
    else:
        d.rectangle((x,y,x+w,y+h0),fill='#fbfdff',outline=color,width=2)
        for u in range(a+1):d.line((x+u*scale,y,x+u*scale,y+h0),fill=color,width=2)
        for v in range(b+1):d.line((x,y+v*scale,x+w,y+v*scale),fill=color,width=2)
        question='How many smallest unit squares are in this rectangular grid? Count only unit squares.'
        val=len({(q,p)for q in range(a)for p in range(b)})
        code=f'cols={a}\nrows={b}\nresult=cols*rows'
    buf=io.BytesIO();im.save(buf,format='PNG')
    return buf.getvalue(),question+' Return the number only.',code,str(float(val))if val!=int(val)else str(int(val))
def main():
    root=D/'early';root.mkdir(exist_ok=True)
    hist=json.loads((g.HERE/'history_hashes.json').read_bytes())
    for k,v in hist['manifests'].items():assert h((g.ROOT/k).read_bytes())==v
    used=set(hist['pixel_hashes']+hist['base_hashes']+hist['training_hashes'])
    for folder in (g.HERE,D/'grids/images'):
        for pic in folder.glob('*.png'):used.update((h(pic.read_bytes()),g.pixel_hash(pic.read_bytes())))
    check=gate();rng=random.Random(189735);answers={};public=[];files={}
    with g.sandbox.SandboxPool(1)as pool:
        for kind in ('area','perimeter','triangle','count'):
            used_dims=set()
            for i in range(20):
                for _ in range(500):
                    a=rng.randrange(5,15);b=rng.randrange(3,11)
                    if a<b or (a,b)in used_dims or (a+1,b)in used_dims:continue
                    samples=[make(i+(20 if kind=='perimeter'else 0),kind,aa,b)for aa in (a,a+1)]
                    if any({h(p),g.pixel_hash(p)}&used for p,_,_,_ in samples):continue
                    break
                else:raise RuntimeError('pool')
                used_dims.update([(a,b),(a+1,b)]);assert samples[0][-1]!=samples[1][-1]
                for blob,q,code,y in samples:
                    key=h(blob)[:24];name=key+'.png'
                    assert execute(pool,code)==Fraction(y)
                    used.update([h(blob),g.pixel_hash(blob)])
                    files[name]=blob
                    (root/name).write_bytes(blob)
                    meta=dict(split='train',family=kind,source='v7_original_early',diagnostic_only=True,eligible_for_training=False,
                              image_sha256=h(blob),group_id=f'early-{kind}-{i}')
                    row=dict(id=key,kind='math',prefix='[CALC]',prompt=g.pp.build_math_calc_prompt(q),target=code,image=name,meta=meta)
                    assert check.admit(row,root)
                    public.append(dict(id=key,prompt=q,image=name))
                    answers[key]=dict(value=y,kind=kind,group=meta['group_id'])
    assert len(public)==len(files)==len(answers)==160
    rng.shuffle(public)
    path=D/'early.zip'
    with zipfile.ZipFile(path,'x')as z:
        for n,b in [('items.json',json.dumps(public,separators=(',',':')).encode()),*files.items()]:
            e=zipfile.ZipInfo(n,(2026,12,25,0,0,0));e.external_attr=0o100600<<16
            z.writestr(e,b,compress_type=zipfile.ZIP_DEFLATED)
    (D/'early_truth.json').write_text(json.dumps(answers))
    print(h(path.read_bytes()),h((D/'early_truth.json').read_bytes()))
if __name__=='__main__':main()
