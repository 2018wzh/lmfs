"""Exact public-example rules for adjacent cells, repeated blocks and missing pixels."""
from collections import Counter, defaultdict
import time
from harness.arc_v6 import frozen,shape,colors,flatten,sym,T,cc,PLUS,CROSS
from harness.arc_more import solve_arc_cpu as prior

def reflect(g):
    h,w=shape(g)
    # Reflections may complete an image obscured by a single color.
    for hole in colors(g):
        for i,x in enumerate(sym(g)[1:],1):
            if shape(x)!=shape(g):continue
            fixed=tuple(tuple(v if v!=hole else z for v,z in zip(a,b)) for a,b in zip(g,x))
            yield ('reflect',hole,i),fixed
        for axis in range(2):
            a=T(g) if axis else g
            for period in range(1,min(9,len(a[0])//2+1)):
                lines=[]
                for row in a:
                    groups=[set(row[j::period])-{hole} for j in range(period)]
                    if any(len(c)!=1 for c in groups):break
                    pat=tuple(next(iter(s)) for s in groups)
                    lines.append(tuple(pat[j%period] for j in range(len(row))))
                if len(lines)==len(a):yield ('fill_period',hole,axis,period),T(lines) if axis else tuple(lines)

def reduce_block(g):
    h,w=shape(g)
    for factor in (2,3,4,5,6):
        if h%factor or w%factor:continue
        for nr,nc,role in ((h//factor,w//factor,'side'),(factor,factor,'count')):
            if (nr,nc)==(h,w):continue
            a,b=h//nr,w//nc
            blocks=[[Counter(g[i*a+x][j*b+y] for x in range(a) for y in range(b)) for j in range(nc)] for i in range(nr)]
            for op in ('major','ink','presence','distinct','rare','count'):
                def select(c):
                    if op=='presence':return int(any(c))
                    if op=='distinct':return len(c)
                    if op=='count':return sum(n for v,n in c.items() if v)
                    if op=='ink':
                        c={k:v for k,v in c.items() if k}
                        if not c:return 0
                    best=(min if op=='rare' else max)(c.values())
                    cand=[v for v,n in c.items() if n==best]
                    return cand[0] if len(cand)==1 else -1
                z=tuple(tuple(select(c) for c in row) for row in blocks)
                if all(0<=v<=9 for v in flatten(z)):yield ('reduce',factor,role,op),z

def pattern(g):
    h,w=shape(g)
    if max(h,w)>5:return
    for op,m in enumerate(sym(g)):
        if shape(m)!=shape(g):continue
        for fill in ('source','block','inverted'):
            def cell(i,j,x,y):
                a,b=g[i][j],m[x][y]
                if fill=='inverted':return a if b==0 else 0
                return (a if fill=='source' else b) if a and b else 0
            z=tuple(tuple(cell(i,j,x,y) for j in range(w) for y in range(w)) for i in range(h) for x in range(h))
            yield ('pattern',op,fill),z

def local(g):
    h,w=shape(g)
    for dirs in (PLUS,CROSS,PLUS+CROSS):
        label=len(dirs),dirs[0]
        groups=defaultdict(set)
        for i,row in enumerate(g):
            for j,v in enumerate(row):
                nbr=[g[i+a][j+b] for a,b in dirs if 0<=i+a<h and 0<=j+b<w]
                palette=set(nbr)-{0}
                for feature,x in (('degree',sum(bool(c) for c in nbr)),('same',nbr.count(v)),
                                  ('diversity',len(palette)),('edge',int(i in (0,h-1) or j in (0,w-1)))):
                    groups[feature,x,int(bool(v))].add((i,j))
                if len(palette)==1:groups['neighbor',next(iter(palette)),int(bool(v))].add((i,j))
        for feature,pts in groups.items():
            yield ('local',label,*feature),pts
    for diag in (False,True):
        for mixed in (False,True):
            groups=defaultdict(set)
            for obj in cc(g,0,diag,not mixed):
                rows,cols=zip(*obj);r,s,c,d=min(rows),max(rows),min(cols),max(cols)
                ink={g[i][j] for i,j in obj}
                for p in obj:
                    i,j=p
                    for tag,condition in [('perimeter',i in (r,s) or j in (c,d)),('corners',i in (r,s) and j in (c,d)),
                                           ('vertical',s-r>d-c),('horizontal',s-r<d-c),('multi',len(ink)>1),
                                           ('inside',r<i<s and c<j<d)]:
                        if condition:groups[tag].add(p)
                for p in obj:
                    for di,dj in PLUS+CROSS:
                        t,u=p[0]+di,p[1]+dj
                        if 0<=t<h and 0<=u<w and not g[t][u]:
                            groups['halo'].add((t,u))
                            if (di,dj) in PLUS:groups['halo4'].add((t,u))
                            else:groups['halo_diag'].add((t,u))
            for k,pts in groups.items():yield ('region',diag,mixed,k),pts

def emit(g,kind):
    if kind=='same':
        yield from reflect(g)
        for key,mask in local(g):
            yield key,tuple(tuple(-1 if (i,j) in mask else v for j,v in enumerate(row)) for i,row in enumerate(g))
    if kind=='small':yield from reduce_block(g)
    if kind=='large':yield from pattern(g)

def more(pairs,test_input,budget_ms):
    start=time.monotonic()
    if len(pairs)<2 or budget_ms<=1:return None
    end=start+budget_ms/1000
    train=[(frozen(a),frozen(b)) for a,b in pairs]
    if all(a==b for a,b in train):return None
    if all(shape(a)==shape(b) for a,b in train):kind='same'
    elif all(len(a)>=len(b) and len(a[0])>=len(b[0]) for a,b in train):kind='small'
    elif all(len(a)<=len(b) and len(a[0])<=len(b[0]) for a,b in train):kind='large'
    else:return None
    pool={}
    for idx,(g,y) in enumerate(train):
        ok={}
        for key,z in emit(g,kind):
            if time.monotonic()>end:return None
            if idx and key not in pool or shape(z)!=shape(y):continue
            remap=pool.get(key,{}).copy()
            for v,t in zip(flatten(z),flatten(y)):
                if v==-1 or (key[0]=='reduce' and key[-1]=='presence'):
                    if remap.setdefault(v,t)!=t:break
                elif v!=t:break
            else:ok[key]=remap
        pool=ok
        if not pool:return None
    result={}
    for key,z in emit(frozen(test_input),kind):
        if time.monotonic()>end:return None
        if key not in pool:continue
        f=pool[key]
        if key[0]=='reduce' and key[-1]=='presence' and any(v not in f for v in flatten(z)):continue
        y=tuple(tuple(f.get(c,c) for c in row) for row in z)
        if min(shape(y))<1 or max(shape(y))>30 or -1 in flatten(y):continue
        result[key]=y
    if time.monotonic()>end or len(set(result.values()))!=1:return None
    k=next(iter(result))
    return dict(rule='v6_relation_'+str(k),output=[list(r) for r in result[k]],
                elapsed_ms=(time.monotonic()-start)*1000,candidates=len(result))

def solve_arc_cpu(pairs,test_input,budget_ms=180):
    t=time.monotonic()
    if budget_ms<=0 or not pairs or any(not m or not m[0] or max(shape(m))>30 or
               any(len(row)!=len(m[0]) or any(type(x)!=int or not 0<=x<=9 for x in row) for row in m)
               for m in [test_input]+[x for pair in pairs for x in pair]):return None
    r=prior(pairs,test_input,budget_ms=budget_ms)
    if r is not None:return r
    return more(pairs,test_input,budget_ms-(time.monotonic()-t)*1000)
