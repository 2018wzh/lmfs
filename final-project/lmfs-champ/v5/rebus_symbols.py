"""Training rebus variant. Keep every answer in its original split."""
from pool import *
from emoji_sources import pairs,p
from PIL import Image,ImageDraw,ImageFont
gate=Gate(HERE/'symbols')
seen={}
for subset in ('train','dev','check'):
    for f in [HERE/'pictures'/(subset+'.jsonl'),HERE/(subset+'.jsonl')]:
        for r in load(f):
            if r['kind']=='picture':
                assert seen.setdefault(r['target'],subset)==subset
font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',88)
meta=json.loads((p/'attribution.json').read_text())
assert meta['sha256']['LICENSE-GRAPHICS'] and (p/'LICENSE-GRAPHICS').stat().st_size>100
for i,(a,cells) in enumerate(pairs):
    if a in gate.ex['picture_answers'] or seen.get(a) in ('dev','check'):continue
    card=Image.new('RGB',(680,380),'#fffdf5')
    draw=ImageDraw.Draw(card)
    files=[]
    for idx,c in enumerate(cells):
        x=100+160*idx
        if ord(c)<128 or '\u4e00'<=c<='\u9fff':
            draw.text((x,182),c,font=font,anchor='mm',fill='#202834')
        else:
            file='%x.png'%ord(c)
            assert v3.file_sha256(p/file)==meta['sha256']['assets/72x72/'+file]
            with Image.open(p/file) as im:
                shape=im.convert('RGBA').resize((105,105),Image.Resampling.LANCZOS)
                card.paste(shape,(x-52,138),shape)
            files.append(file)
    fname='images/symbols/'+str(i)+'.png'
    (gate.out/fname).parent.mkdir(exist_ok=True,parents=True)
    card.save(gate.out/fname)
    gate.add(row('picture','idiom:'+a,pp.build_picture_prompt('请把画面中的图标、文字和数字连起来，写出一个四字成语。只写答案。'),a,fname,source='Twemoji 14.0.2, CC BY 4.0, Twitter and other contributors',icons=files,repeated_answer=a in seen),part=seen.get(a))
gate.save()
