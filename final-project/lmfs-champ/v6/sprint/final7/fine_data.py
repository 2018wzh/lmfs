"""Diagnostic only. A fixed public high-resolution image, its overview and detail derive from the same bytes."""
from pathlib import Path
import sys,json,io,random,zipfile,hashlib,itertools,math
from PIL import Image,ImageDraw,ImageFont
from native_data import package,sha,gate,vd,SITES,box,D
def main():
    rng=random.Random(256979)
    root=D/'fine_inputs';root.mkdir(exist_ok=True)
    pool=gate()
    known={t['meta'].get('image_sha256') for t in map(json.loads,zipfile.ZipFile(D/'native_data.zip').read('train.jsonl').splitlines())}
    assets={};labels={};data=[]
    for j,letter in enumerate(SITES):
        for k in range(6):
            left=11+5*j+k*7
            first=2+2*k
            step=1 if k%2==0 else -1
            op=('+','−','×')[k%3]
            y,x=divmod(j,3)
            cx=240+480*x+rng.randint(-23,23);cy=180+360*y+rng.randint(-12,12)
            face=ImageFont.truetype('C:/Windows/Fonts/'+['consola.ttf','arialbd.ttf','verdana.ttf'][k%3],(25,34,41)[(j+k)%3])
            bg=rng.choice(('#f3f6fa','#f7f7ef','#f8f3ea'))
            for number in (first,first+step):
                im=Image.new('RGB',(1440,1080),bg);draw=ImageDraw.Draw(im)
                expr=f'{left} {op} {number}'
                b=draw.textbbox((cx,cy),expr,font=face,anchor='mm')
                assert b[2]-b[0]<310
                draw.rounded_rectangle((cx-170,cy-65,cx+170,cy+65),20,outline='#344e76',width=6,fill='white')
                draw.text((cx,cy),expr,font=face,fill='#173652',anchor='mm')
                roi=box(*im.size,letter)
                assert roi[0]<=b[0]<b[2]<=roi[2]and roi[1]<=b[1]<b[3]<=roi[3]
                target={'+':left+number,'−':left-number,'×':left*number}[op]
                cross={'+':sum([left,number]),'−':sum([left,-number]),'×':sum([left]*number)}[op]
                assert cross==target
                buf=io.BytesIO();im.save(buf,format='PNG');raw=buf.getvalue()
                uid=sha(raw)[:24];name=uid+'.png';assert sha(raw)not in known and uid not in labels
                q='Find the printed arithmetic expression in the image and evaluate it. Give only the number.'
                path=root/name;path.write_bytes(raw)
                item=dict(id='fine_'+uid,kind='math',prefix='[CHECK]',image=name,prompt='[CHECK]\n'+q,target=expr+' = '+str(target),
                          meta=dict(group_id=f'fine_{j}_{k}',split='train',image_sha256=sha(raw),source='original_synthetic',diagnostic_only=True,eligible_for_training=False))
                assert pool.admit(item,root) and vd.pixel_hash(raw)not in pool.im
                assets[name]=raw;labels[uid]=dict(action=letter,answer=target,pair=item['meta']['group_id'],box=b)
                data.append(dict(id=uid,prompt=q,image=name))
    assert len(labels)==len(data)==108
    rng.shuffle(data)
    digest=package('fine.zip',assets|{'items.json':json.dumps(data).encode()})
    (D/'fine_truth.json').write_text(json.dumps(labels))
    print(digest,sha((D/'fine_truth.json').read_bytes()))
if __name__=='__main__':main()
