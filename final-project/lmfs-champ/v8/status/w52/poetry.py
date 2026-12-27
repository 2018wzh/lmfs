from base import *
from factory18 import poems
books=json.loads(Path('../v5/raw/shijing.json').read_bytes())
allowed={int(x['family'][-3:]) for x in refs('poem')}
assert len(allowed)==274 and len(books)==305
def grams(s):return {s[i:i+3] for i in range(len(s)-2)}
denied=set();blocked=set();train=[]
for i,b in enumerate(books,1):
 for j,p in enumerate(b['content'],1):
    w=re.findall('[㐀-鿿]+',unicodedata.normalize('NFKC',p))
    if i in allowed:train.append((i,b['title'],j,w))
    else:
        denied.update(grams(''.join(w)))
        blocked.update(z for z in w if len(z)>=2)
def ok(s):return not (grams(s)&denied or any(z in s for z in blocked))
pairs={}
for x in poems():
 q=x['prompt'];x['meta']['source']='adjacent'
 assert ok(pp.strip_non_cjk(pp.reconstruct_poem(q.splitlines()[-1],x['target'])))
 pairs[q]=x
n=len(pairs)//2
assert Counter(x['meta']['family'] for x in pairs.values())=={'reverse':n,'forward':n}
extra=defaultdict(dict);amb=set()
for i,title,j,w in train:
 for h in range(len(w)-1):
    a,b=w[h:h+2]
    if min(len(a),len(b))<3 or a==b or not ok(a+b):continue
    for size,pos,anchor,f in [(2,0,True,'title_reverse'),(3,1,True,'middle'),(3,0,False,'reverse'),(4,0,False,'reverse'),(2,1,True,'forward'),(3,2,False,'forward')]:
        z=w[h:h+size]
        if len(z)!=size or min(map(len,z))<3:continue
        pre=f'《{title}》第{j}章\n' if anchor else ''
        if not ok(pp.strip_non_cjk(pre)+''.join(z)) or not ok(''.join(z)):continue
        t=z[pos]
        if t in z[:pos]+z[pos+1:]:continue
        full=pre+'，'.join(z)+'。'
        z[pos]='＿'*len(t)
        raw=pre+'，'.join(z)+'。'
        q=pp.build_poem_prompt(raw)
        if t in q:continue
        assert pp.reconstruct_poem(q,t)==full
        d=extra[f]
        if q in d and d[q]['target']!=t:amb.add(q)
        d[q]=row('poem',f,q,t,work=i,source=f)
l=list(pairs.values())
u=math.ceil(n/5)
for f,k in [('reverse',13*u-n),('forward',5*u-n),('title_reverse',u),('middle',u)]:
 a=[x for q,x in extra[f].items() if q not in amb and q not in pairs]
 print(f,len(a),k,flush=True)
 random.Random(52).shuffle(a)
 assert len(a)>=k
 l.extend(a[:k])
for x in l:
 q=x['prompt'];t=x['target']
 assert pp.extract_poem_skeleton(q).missing_count==len(t) and x['meta']['work'] in allowed
 assert ok(pp.strip_non_cjk(pp.reconstruct_poem(q,t))) and ok(t)
print(Counter(x['meta']['family'] for x in l),len(set(x['meta']['work'] for x in l)))
export('poem_rev_3k',l)
