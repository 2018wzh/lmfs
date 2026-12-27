"""Build a sealed-for-this-run diagnostic. It is not the independent Blind 16."""
from pool import *
from collections import defaultdict
from PIL import Image,ImageDraw,ImageFont
import tarfile,shutil,math
p=HERE/'review7'
assert not p.exists()
p.mkdir()
gate=Gate(p)
rng=random.Random(943051)
seen_groups=set()
seen_ids=set()
seen_images=set()
seen_prompts=set()
riddle_answers=set()
pic_answers=set()
for f in [HERE/'train.jsonl',HERE/'only_arc.jsonl',*[HERE/d/'train.jsonl' for d in ['s1','s2','s3','control60','b4','b5']]]:
    for r in load(f):
        assert r['meta'].get('split','train')=='train'
        seen_groups.add(r['meta'].get('group_id'))
        seen_ids.add(r['id'])
        seen_prompts.add((r['prompt'],r['target']))
        if r['image']:seen_images.add(r['meta']['image_sha256'])
        if r['kind']=='riddle':riddle_answers.add(r['target'])
        if r['kind']=='picture':pic_answers.add(r['target'])
gate.hist_images=seen_images
samples=[]
taken=Counter()
def admit(r,folder=None):
    m=r['meta']
    assert m['group_id'] not in seen_groups and r['id'] not in seen_ids
    assert m.get('split','check')=='check'
    if (r['prompt'],r['target']) in seen_prompts:return False
    if r['image'] and folder:
        f=HERE/folder/r['image']
        assert v3.file_sha256(f)==m['image_sha256'] and m['image_sha256'] not in seen_images
        dst=p/r['image']
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dst)
    if gate.add(r,'check'):
        taken[r['kind']]+=1
        return True
    return False
for folder,pref in [('cast','[CAST]'),('verses','[POEM]'),('pictures','[PICTURE]'),('rules','[GRID]'),('replay','[CODE]'),('','[RIDDLE]')]:
    src=HERE/folder/'check.jsonl'
    if folder:assert v3.file_sha256(src)==json.loads((src.parent/'manifest.json').read_text('utf8'))['check']['sha256']
    rs=load(src)
    rng.shuffle(rs)
    used=Counter()
    for r in rs:
        if r['prefix']!=pref:continue
        if folder=='cast' and len(r['meta']['visible_tiles'])!=2:continue
        if folder=='pictures' and r['target'] in pic_answers:continue
        if not folder:
            if r['target'] in riddle_answers:continue
            r['meta']['group_id']='held_riddle:'+r['target']
        group=r['meta']['group_id']
        if used[group]>={'replay':10,'rules':5}.get(folder,1):continue
        if admit(r,folder):used[group]+=1
        if taken[r['kind']]==10:break
# Distinct from all six procedural geometry families used in S1. These inputs are never sent to Qwen4.
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',28)
for i in range(10):
    im=Image.new('RGB',(600,390),'white');d=ImageDraw.Draw(im)
    if i%2:
        legs=[(6,8),(9,12),(8,15),(5,12),(12,16)]
        a,b=legs[i//2];c=math.isqrt(a*a+b*b)
        assert c*c==a*a+b*b
        d.line([(165,300),(165,75),(475,300),(165,300)],fill='black',width=4)
        d.line([(165,278),(187,278),(187,300)],fill='black',width=3)
        d.text((124,181),str(a),fill='black',font=font)
        d.text((311,312),str(b),fill='black',font=font)
        value=a+b+c
        q='Find the perimeter of this right triangle using its two labeled legs. Give a number only.'
        topic='triangle_perimeter'
    else:
        values=[rng.randrange(1,9) for _ in range(4)]
        for j,n in enumerate(values):
            x=97+j*124
            d.rectangle((x,330-30*n,x+67,330),fill=['#266fb3','#dc7928','#266fb3','#dc7928'][j])
            d.text((x+24,295-30*n),str(n),fill='black',font=font)
        d.line((53,331,567,331),fill='black',width=3)
        value=values[0]+values[2]-values[1]-values[3]
        q='Subtract the combined height of the orange bars from the combined height of the blue bars. Give a signed number.'
        topic='bar_difference'
    img=f'm{i}.png'
    im.save(p/img)
    assert admit(row('math','review:'+topic,'[MATH]\n'+q,str(value),img,source='held_procedural',image_sha256=v3.file_sha256(p/img)))
assert len(taken)==7 and set(taken.values())=={10},taken
gate.save()
public=[];private={}
for x in gate.rows:
    public.append({k:x[k] for k in ('id','kind','image','prompt')})
    private[x['id']]={'target':x['target'],'tests':x['meta'].get('tests'),'group':x['meta']['group_id']}
dump(p/'questions.jsonl',public)
(p/'answers.json').write_text(json.dumps(private,ensure_ascii=False),'utf8')
with tarfile.open(HERE/'review7.tgz','w:gz') as t:
    for n in ['questions.jsonl',*sorted({x['image'] for x in public if x['image']})]:
        t.add(p/n,arcname='review7/'+n)
print(v3.file_sha256(HERE/'review7.tgz'))
