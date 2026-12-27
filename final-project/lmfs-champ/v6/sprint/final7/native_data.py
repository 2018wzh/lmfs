"""Training-only supervised certificates and student view selection, plus a disjoint placement audit."""
from pathlib import Path
import json,os,sys,io,hashlib,random,zipfile,collections,math
from decimal import Decimal
from PIL import Image,ImageDraw,ImageFont
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'native82'))
from harness.native_turn import task_prompt,zoom,box,SITES
from harness import sandbox
from study_pool import gate,C
from train_gate import vd
from short_math.build import facts,training_rows,execute
from fractions import Fraction
from picture_grade import digest,load
N=D/'native_training'
sha=lambda b:hashlib.sha256(b).hexdigest()
def put(name,b):
    p=N/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb')as f:f.write(b)
def package(name,items):
    p=D/name
    data=io.BytesIO()
    with zipfile.ZipFile(data,'w')as z:
        for k,v in sorted(items.items()):
            e=zipfile.ZipInfo(k,(2026,12,25,0,0,0));e.external_attr=0o100600<<16
            z.writestr(e,v,compress_type=zipfile.ZIP_DEFLATED,compresslevel=4)
    if p.exists():assert p.read_bytes()==data.getvalue()
    else:p.write_bytes(data.getvalue())
    return sha(p.read_bytes())
def diagram(rng,index,action,hold):
    # Each 9-image block relocates exactly the same printed operation, using the same answer in all positions.
    p,q=index
    mark,row=divmod(p,3)
    op=['+','-','×'][mark%3]
    num=[p*5+11,3+q]if not hold else [p*5+12,2+q]
    a,b=max(num),min(num)
    answer={'+':a+b,'-':a-b,'×':a*b}[op]
    assert Fraction(answer)=={'+':Fraction(a)+b,'-':Fraction(a)-b,'×':Fraction(a)*b}[op]
    bg=rng.choice(('#f0f5f7','#f9f2ef','#f7f6ea'))
    im=Image.new('RGB',(540,414),bg)
    d=ImageDraw.Draw(im)
    j,i=divmod(SITES.index(action),3)
    x=90+180*i+rng.randint(-8,8);y=69+138*j+rng.randint(-7,7)
    expr=f'{a} {op} {b}'
    font=ImageFont.truetype('C:/Windows/Fonts/'+rng.choice(['georgia.ttf','consola.ttf','verdana.ttf','arialbd.ttf']),rng.randint(21,28))
    x0,y0,x1,y1=d.textbbox((x,y),expr,font=font,anchor='mm')
    assert x1-x0<144 and y1-y0<93
    d.rounded_rectangle((x-76,y-34,x+76,y+34),10,fill='#ffffff',outline='#687984',width=2)
    d.text((x,y),expr,font=font,fill='#173652',anchor='mm')
    l,t,r,bottom=box(*im.size,action)
    assert l<=x0<x1<r and t<=y0<y1<bottom
    f=io.BytesIO();im.save(f,format='PNG')
    text='Find the printed arithmetic expression in the image and evaluate it. Give only the number.'
    proof=f'The printed expression is {expr}. Its value is {answer}.'
    return f.getvalue(),text,proof,str(answer)
def matrix_text(facts):
    cells=facts['cells'];family=facts['kind'];h,w=len(cells),len(cells[0])
    row_sum=[sum(t)for t in cells]
    if family=='rows':
        fn=max if facts['large']else min
        vals=[fn(t)for t in cells];assert sum(vals)==facts['answer']
        return 'The '+('maxima' if facts['large']else 'minima')+' by row are '+str(vals)+'. Their sum is '+str(sum(vals))+'.'
    if family=='path':
        op=max if facts['large']else min
        prev=[]
        for row in cells:
            new=[]
            for j,x in enumerate(row):new.append(x+op(new[-1:]+prev[j:j+1]or[0]))
            prev=new
        assert prev[-1]==facts['answer']
        return 'For each cell add its entry to the '+('larger'if facts['large']else 'smaller')+' reachable total from above or left. The final row is '+str(prev)+'.'
    def variability(grid):
        return sum(sum(abs(x-y) for x,y in zip([0,*r],[*r,0]))for r in grid)
    a,b=variability(cells),variability(zip(*cells))
    top=sum(v>0 for t in cells for v in t) if family=='surface'else 0
    assert a+b+top==facts['answer']
    return ('Top faces = '+str(top)+'. 'if top else '')+f'Horizontal and vertical boundary totals are {a} and {b}. The total is {a+b+top}.'
def main():
    assert __debug__
    rng=random.Random(122840)
    records=[];assets={};held=[];known={};gs=gate();trial=gate()
    p=D/'grids'
    assert digest(p/'admitted.jsonl')=='fbebb7719d52b25927b0d778ddbcf71714e3e28bb526adbb3f44aacb913f048e'
    assert digest(p/'truth.jsonl')=='b625860ab74cc4e93c78ea75c51b6527d4d8b84d3d081e8eabdb29d697b264e8'
    assert digest(C/'train.jsonl')=='54de7be6938eca26dee3d1a4b18b9c19ad5ce8d098087ce604eaa2d2fb9b34e7'
    assert digest(D/'transfer77.jsonl')=='b988f7a91a6da70ea63b18bc7b188ff01318f60195a53a4b32f932cc9aafc11f'
    assert digest(D/'lessons.zip')=='cf39c37be498146400217fdb659ed5015b891e6648ca745181b3b0156a9376f7'
    allowed={t['id']for t in map(json.loads,zipfile.ZipFile(D/'lessons.zip').read('reader.jsonl').splitlines()) if t['meta']['source']=='v7_generated'}
    assert len(allowed)==250
    assert digest(D/'picture_evidence.json')=='35834294fcb6547abaeb4db6066543f87a466542eb62e3c76050c084c79544da'
    grid={t['id']:t for t in load(p/'truth.jsonl')}
    seen=set();skipped=Counter()
    def add(kind,family,raw,q,proof,y,act=None,*,diagnostic=False):
        nonlocal gs
        assert act is None or (len(act)==1 and act in SITES+'X')
        sig=sha(raw);uid='n82_'+sig[:24]
        assert sig not in seen and not {sig,vd.pixel_hash(raw)}&gs.im
        seen.add(sig)
        if act and act!='X':
            crop,_=zoom(raw,act)
            assert not {sha(crop),vd.pixel_hash(crop)}&gs.im
        fmt=task_prompt(q,kind,act is not None)
        assert '<|'not in fmt+proof+y and '<think>'not in fmt+proof+y
        label=(('<zoom>'+act+'</zoom>\n')if act else '')+proof+'\n</think>\n\n'+y
        row=dict(id=uid,kind=kind,prefix='[CHECK]',image='images/'+sig[:24]+'.png',prompt='[CHECK]\n'+fmt,target=label,
            meta=dict(split='train',family=family,source='native82_training',group_id='n82_'+sig[:24],action=act,image_sha256=sig,native=True,
                diagnostic_only=diagnostic,eligible_for_training=not diagnostic))
        put(row['image'],raw)
        if diagnostic:
            assert trial.admit(row,N)
            held.append(dict(id=uid,image=row['image'],prompt=q))
            known[uid]=dict(action=act,answer=y)
            return
        import copy
        test=copy.copy(gs);test.ids=gs.ids.copy();test.pt=gs.pt.copy()
        if not test.admit(row,N):
            skipped[family]+=1
            return False
        gs=test
        assets[row['image']]=raw
        records.append(row)
        return True
    for i in range(25):
        for action in SITES:
            raw,q,proof,v=diagram(rng,(i,(i*7+2)%9),action,i>=20)
            add('math','relocated',raw,q,proof,v,action,diagnostic=i>=20)
    assert len(held)==45 and len(records)==180
    groups=defaultdict(list)
    for row in load(p/'admitted.jsonl'):
        if row['id']in allowed:groups[row['meta']['family']].append(row)
    for kind,rows in sorted(groups.items()):
        rng.shuffle(rows);used=0
        for r in rows:
            if used==45:break
            t=grid[r['id']]
            step=matrix_text(t)
            if used<24:act=None
            elif used<28:act='X'
            else:
                # Choose the area with the largest digit among the most densely populated rows.
                a=t['cells'];height=len(a);width=len(a[0])
                i,j=max(((i,j)for i in range(height)for j in range(width)),key=lambda x:(a[x[0]][x[1]],sum(a[x[0]])))
                act=SITES[min(2,int(3*(i+.5)/height))*3+min(2,int(3*(j+.5)/width))]
            if add('math',kind,(p/r['image']).read_bytes(),r['prompt'].splitlines()[1],step,str(t['answer']),act):used+=1
        assert used==45,(kind,used)
    evidence=json.loads((D/'picture_evidence.json').read_bytes())
    pic=zipfile.ZipFile(D/'picture_train.zip')
    prompts={r['id']:r['prompt']for r in json.loads(pic.read('inputs.json'))}
    pr=[r for r in load(D/'transfer77.jsonl')if r['prefix']=='[PICTURE]']
    assert len(pr)==64
    for i,r in enumerate(pr):
        uid=r['meta']['image_sha256'][:24]
        obs=evidence[uid]
        q=prompts[uid];clue='可核对的图面线索为“'+obs['evidence']+'”。'
        action=None if i%2==0 else ('X'if obs['family']not in ('anagram','symbol')else 'E')
        add('picture','picture',pic.read(r['image']),q,clue,r['target'],action)
    source={r['id']:r for r in training_rows()}
    observed=collections.Counter()
    for t in load(C/'train.jsonl'):
        if len(records)>=512:break
        if t['kind']!='math':continue
        ref=source[t['id']];f=ref['meta']['family']
        if f not in ('angular','stack'):continue
        if observed[f]>=60:continue
        a=facts(ref)
        if f=='angular':
            result=180-sum(a)
            clue=f'The adjacent angles sum to 180 degrees. The missing angle is 180 - {a[0]} - {a[1]} = {result}.'
        else:
            totals=[sum(x)for x in a];result=sum(totals)
            clue='Adding all stacks gives row totals '+str(totals)+'. The total is '+str(result)+'.'
        assert Decimal(str(result))==Decimal(str(ref['meta']['answer']))
        blob=(C/t['image']).read_bytes();assert sha(blob)==ref['meta']['image_sha256']
        if add('math',f,blob,t['prompt'].splitlines()[1],clue,str(result),'X'if observed[f]%4==0 else None):observed[f]+=1
    assert len(records)==512
    pool=load(C/'train.jsonl')
    rng.shuffle(pool)
    for k in ['code','math','picture','poem','cast','riddle','arc','object']:
        got=0
        for t in pool:
            if t['kind']!=k:continue
            if t.get('image') and t['meta']['image_sha256']in seen:continue
            if not gs.admit(t,C):raise ValueError('replay gate')
            r=dict(t)
            if t.get('image'):
                img=(C/t['image']).read_bytes();assert sha(img)==t['meta']['image_sha256']
                r['image']='replay/'+t['image'];assets[r['image']]=img
            records.append(r);got+=1
            if got==32:break
        assert got==32,(k,got)
    rng.shuffle(records)
    assert len(records)==len(gs.ids)==len(gs.pt)==768
    data=b''.join(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()+b'\n'for x in records)
    assets['train.jsonl']=data
    state=hashlib.sha256(b'train.jsonl\0'+hashlib.sha256(data).digest())
    for name in sorted(set(assets)-{'train.jsonl'}):state.update(name.encode()+b'\0'+hashlib.sha256(assets[name]).digest())
    train=package('native_data.zip',assets)
    val=package('native_audit.zip',{'items.json':json.dumps(held).encode()}|{r['image']:(N/r['image']).read_bytes()for r in held})
    assert not set(t['id']for t in records)&known.keys()
    (D/'native_audit_truth.json').write_text(json.dumps(known))
    meta=dict(native=512,replay=256,held=len(held),object_index=True,rejected_before_sampling=skipped,ineligible_for_training=len(known),zip_sha=train,test_sha=val,
              order=state.hexdigest(),by_kind=Counter(t['meta'].get('family')for t in records if t['meta'].get('native')),
              actions=Counter(t['meta'].get('action')or 'plain'for t in records if t['meta'].get('native')))
    (D/'native_sets.json').write_text(json.dumps(meta,indent=2))
    print(meta)
if __name__=='__main__':main()
