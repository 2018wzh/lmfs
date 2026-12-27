"""Parameter pairs from first principles. No task-bank inputs or external image assets."""
from train_gate import *
from PIL import Image, ImageDraw, ImageFont
from itertools import combinations
from collections import defaultdict
import random,io,tarfile,functools
rng=random.Random(660624)
out=D/'diagrams'
side=480; black=(22,32,44); blue=(62,144,210); orange=(244,151,67)
@functools.lru_cache
def font(n):
    return ImageFont.truetype('C:/Windows/Fonts/arial.ttf',n)
def text(draw,p,msg,s=24,fg=black):
    draw.text(p,str(msg),fill=fg,font=font(s),anchor='mm')
def coord(angle,n):
    t=math.radians(angle)
    return 238+n*math.cos(t),270-n*math.sin(t)
def board(dims):
    im=Image.new('RGB',dims,'white')
    return im,ImageDraw.Draw(im)
def angular(q):
    # Three non-overlapping parts of a straight angle. x changes its position.
    base=[rng.randint(32,62),rng.randint(32,62)]
    index=q%3
    def render(delta):
        a=base[0]+delta;b=base[1]
        values=[a,b];values.insert(index,180-a-b)
        im,dr=board((480,354))
        start=0
        for i,val in enumerate(values):
            end=start+val
            mid=(start+end)/2
            color=(219,237,251) if i==index else (251,239,214)
            dr.pieslice((148,180,328,360),start=-end,end=-start,fill=color,outline=black,width=2)
            dr.line([coord(start,0),coord(start,213)],fill=black,width=3)
            text(dr,coord(mid,134),'x' if i==index else str(val)+'°',25)
            start=end
        dr.line([coord(180,0),coord(180,213)],fill=black,width=3)
        text(dr,(238,294),'O',21)
        assert sum(values)==180 and values[index]==180-a-b
        return im,"Three adjacent angles at O make a straight angle. What is x, in degrees?",values[index],f"result = 180 - {a} - {b}"
    return render

def percent(q):
    w,h=rng.choice([(5,4),(5,5),(8,5),(10,5)])
    a=rng.sample(range(w*h),rng.randint(3,w*h-4))
    def render(delta):
        im,dr=board((500,330))
        size=min(49,255//h,433//w)
        filled=set(a+[i for i in range(w*h) if i not in a][:delta])
        for i in range(w*h):
            y,x=divmod(i,w)
            u=250+(x-w/2)*size;v=165+(y-h/2)*size
            dr.rectangle((u,v,u+size,v+size),fill=blue if i in filled else (249,249,248),outline=black,width=2)
        uncolored=w*h-len(filled)
        result=100*len(filled)/(w*h)
        if result.is_integer():
            result=int(result)
        assert 100-(100*uncolored/(w*h))==result
        return im,'All squares have the same area. What percentage of the rectangle is blue?',result,f'blue = {len(filled)}\nresult = 100*blue/({h}*{w})'
    return render

def route(q):
    n=rng.choice((3,4,5))
    nums=[[rng.randint(1,8) for _ in range(n)] for _ in range(n)]
    biggest=q%2==0
    def render(delta):
        m=[r[:] for r in nums]
        m[0][0]+=delta
        opt=max if biggest else min
        dp=[[0]*n for _ in range(n)]
        im,dr=board((420,420))
        for i in range(n):
            for j in range(n):
                x=210+(j-n/2)*70;y=210+(i-n/2)*70
                fill=(210,237,240) if (i,j)==(0,0) else (255,225,187) if (i,j)==(n-1,n-1) else 'white'
                dr.rectangle((x,y,x+70,y+70),fill=fill,outline=black,width=2)
                text(dr,(x+35,y+35),m[i][j],31)
                dp[i][j]=m[i][j]+opt(([dp[i-1][j]] if i else [])+([dp[i][j-1]] if j else []) or [0])
        def evaluate(down):
            a=b=0;s=m[0][0]
            for k in range(2*n-2):
                a+=int(k in down);b+=int(k not in down);s+=m[a][b]
            return s
        val=opt(evaluate(set(u)) for u in combinations(range(2*n-2),n-1))
        assert val==dp[-1][-1]
        question=f"Start at the upper left and move one cell right or down each step until you reach the lower right. Including both endpoints, what is the {'largest' if biggest else 'smallest'} possible sum?"
        code=f'g={json.dumps(m,separators=(",",":"))}\nfor i,r in enumerate(g):\n for j,v in enumerate(r):\n  if i+j:r[j]+={opt.__name__}(([r[j-1]] if j else [])+([g[i-1][j]] if i else []))\nresult=g[-1][-1]'
        return im,question,val,code
    return render

def stack(q):
    h,w=rng.choice([(2,3),(2,4),(3,3),(3,4)])
    nums=[[rng.randint(0,4) for _ in range(w)] for _ in range(h)]
    p=rng.randrange(h);k=rng.randrange(w)
    def render(delta):
        m=[r[:] for r in nums]
        m[p][k]+=delta
        im,dr=board((440,336))
        for i,r in enumerate(m):
            for j,value in enumerate(r):
                x=220+(j-w/2)*86;y=168+(i-h/2)*86
                dr.rectangle((x,y,x+86,y+86),fill=(246-value*13,249-value*7,250),outline=black,width=2)
                text(dr,(x+43,y+43),value,36)
        grid={(i,j,z) for i,row in enumerate(m) for j,v in enumerate(row) for z in range(v)}
        val=sum(1 for _ in grid)
        assert val==sum(map(sum,m))
        return im,"In this top view, each cell shows the height of a stack of unit cubes. An empty cell has height zero. How many cubes are there in total?",val,f"heights={json.dumps(m,separators=(',',':'))}\nresult=sum(map(sum,heights))"
    return render

def build():
    out.mkdir(exist_ok=True)
    gate=Checks()
    seen=set()
    requests=[]
    records=[]
    count=Counter()
    question_set={}
    with SandboxPool(1) as sb,tarfile.open(D/'diagrams.tgz','w:gz',compresslevel=2) as tf:
        for kind in (angular,percent,route,stack):
            for j in range(44):
                fn=kind(j)
                pair=[]
                for idx in (0,1):
                    im,q,a,code=fn(idx)
                    im_bytes=io.BytesIO();im.save(im_bytes,format='PNG');b=im_bytes.getvalue()
                    pix=vd.pixel_hash(b)
                    if pix in gate.im or pix in seen:break
                    seen.add(pix)
                    result=sb.eval_math_calc(code,1.5)
                    assert result['status']=='done' and float(result['result'])==a
                    image_hash=hashlib.sha256(b).hexdigest()
                    group=f'v6diagram:{kind.__name__}:{j}'
                    image=image_hash[:24]+'.png'
                    path=out/image
                    path.write_bytes(b)
                    question=q+' Give only the number.'
                    # Uniform high-level label so the solver gets no formula or ground-truth method.
                    prompt=pp.build_math_calc_prompt(question)
                    r=dict(id=image_hash[:24],prefix='[CALC]',prompt=prompt,target=code,image=image,kind='math',
                        meta=dict(split='train',group_id=group,family=kind.__name__,source='v6_original',image_sha256=image_hash,answer=a))
                    if not gate.admit(r,out):break
                    pair.append(r)
                if len(pair)!=2:continue
                assert pair[0]['meta']['answer']!=pair[1]['meta']['answer']
                for r in pair:
                    count[kind.__name__]+=1
                    tf.add(out/r['image'],arcname=r['image'])
                    records.append(r)
                    requests.append(dict(id=r['id'],image=r['image'],prompt=r['prompt'].split('\n')[1]))
        rng.shuffle(requests)
        data=json.dumps(requests,ensure_ascii=False).encode('utf8')
        info=tarfile.TarInfo('tasks.json');info.size=len(data);tf.addfile(info,io.BytesIO(data))
    (out/'records.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in records),'utf8')
    summary=dict(n=len(records),kinds=count,groups=len(records)//2,package=sha(D/'diagrams.tgz'))
    (out/'report.json').write_text(json.dumps(summary,indent=2)+'\n','utf8')
    print(summary)
if __name__=='__main__':build()
