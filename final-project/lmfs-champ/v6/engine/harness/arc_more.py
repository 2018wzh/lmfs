"""Second tier of input-conditioned geometry programs using public input-output pairs."""
import time
from collections import Counter,defaultdict
from harness.arc_v6 import frozen,T,shape,colors,sym,flatten,convert,parts,PLUS,CROSS,cc,solve_arc_cpu as simple
from itertools import product

def bbox(points):
    ys,xs=zip(*points)
    return min(ys),min(xs),max(ys)+1,max(xs)+1

def modes(c):
    if not c:return []
    m=max(c.values())
    return [v for v in c if c[v]==m]

def feature_color(g):
    c=colors(g)
    no_bg=Counter({k:v for k,v in c.items() if k})
    for label,t in [('fg',no_bg),('all',c)]:
        for rank,sel in [('max',max),('min',min)]:
            if t:
                v=sel(t.values());good=[a for a in t if t[a]==v]
                if len(good)==1:yield label+rank,good[0]
    for corner,(r,c) in enumerate(((0,0),(0,-1),(-1,0),(-1,-1))):
        yield 'corner'+str(corner),g[r][c]

def box_crop(g,points):
    i,j,k,l=bbox(points)
    return tuple(row[j:l] for row in g[i:k])

def boxes(g):
    h,w=shape(g)
    for c in set(flatten(g))-{0}:
        pts={(i,j) for i,r in enumerate(g) for j,v in enumerate(r) if v==c}
        i,j,stop,end=bbox(pts)
        block=box_crop(g,pts)
        yield ('color_crop',c),block
        if stop-i>=3 and end-j>=3:
            yield ('interior',c),tuple(row[1:-1] for row in block[1:-1])
        if len(pts)==1:
            at=(i,j)
            for size in (1,2):
                distant=tuple(tuple(g[x][y] if 0<=x<h and 0<=y<w else 0 for y in range(j-size,j+size+1)) for x in range(i-size,i+size+1))
                yield ('local',c,size),distant
    for rank,c in feature_color(g):
        pts={(i,j) for i,r in enumerate(g) for j,v in enumerate(r) if v==c}
        yield ('rank_crop',rank),box_crop(g,pts)
        if c:yield ('alone',rank),((c,),)
    for d,uni in [(False,True),(True,True),(False,False),(True,False)]:
        objects=cc(g,0,d,uni)
        if not objects:continue
        groups=defaultdict(list)
        for obj in objects:
            top,left,bottom,right=bbox(obj)
            hh,ww=bottom-top,right-left
            avu=len({g[a][b] for a,b in obj})
            block=box_crop(g,obj)
            norm=tuple(tuple(g[i][j] if (i,j) in obj else 0 for j in range(left,right)) for i in range(top,bottom))
            scores=dict(area=len(obj),box_area=hh*ww,colors=avu,top=top,left=left,
                        width=ww,height=hh,empty=hh*ww-len(obj),inner=0 if top==0 or left==0 or bottom==h or right==w else 1)
            for feature,v in scores.items():
                groups[feature].append((v,block,norm))
        for feature,values in groups.items():
            for direction,choose in [('min',min),('max',max)]:
                target=choose(a for a,b,c in values)
                options=[(b,c) for a,b,c in values if a==target]
                for channel in (0,1):
                    versions={v[channel] for v in options}
                    if len(versions)==1:
                        yield ('extract',d,uni,feature,direction,channel),versions.pop()

def panels(g):
    h,w=shape(g)
    for axis in (0,1):
        for n in (2,3,4):
            for gap in (0,1):
                b=parts(g,axis,n,gap)
                if not b:continue
                for key in ('colors','ink','mode','sym','corners'):
                    def value(a):
                        if key=='colors':return len(colors(a))
                        if key=='sym':return sum(k==a for k in sym(a))
                        if key=='corners':return len({a[0][0],a[0][-1],a[-1][0],a[-1][-1]})
                        if key=='ink':return sum(v!=0 for v in flatten(a))
                        return max(colors(a).values())
                    scores=[value(z) for z in b]
                    for op,fn in [('min',min),('max',max)]:
                        s=fn(scores)
                        if scores.count(s)==1:yield ('panel',n,axis,gap,key,op),b[scores.index(s)]
                if n==2:
                    for j,v in enumerate(sym(b[1])):
                        if shape(b[0])!=shape(v):continue
                        yield ('overlay_opposite',axis,gap,j),tuple(tuple(y if not x else 0 for x,y in zip(ra,rb)) for ra,rb in zip(b[0],v))

def same(g):
    h,w=shape(g)
    occupied=[(i,j) for i,r in enumerate(g) for j,v in enumerate(r) if v]
    if not occupied:return
    for axis in range(2):
        a=g if not axis else T(g)
        back=(lambda g:g) if not axis else T
        for f,op in [('all_sorted',lambda r:sorted(r)),('fg_sorted',lambda r:sorted(x for x in r if x)+[0]*r.count(0)),
                      ('invert_fg',lambda r:tuple(next(it) if x else 0 for it in [iter([v for v in r[::-1] if v])] for x in r))]:
            out=tuple(tuple(op(r)) for r in a)
            yield (f,axis),back(out)
            yield (f,axis,'rev'),back(tuple(r[::-1] for r in out))
        for match in ('one','unique','span','ends','both_sides'):
            out=[list(r) for r in a]
            for i,r in enumerate(a):
                xs=[k for k,v in enumerate(r) if v]
                if not xs:continue
                if match=='unique' and len(set(r)-{0})==1:out[i]=[r[xs[0]]]*len(r)
                if match=='span' and len(xs)>=2 and r[xs[0]]==r[xs[-1]]:out[i][xs[0]:xs[-1]+1]=[r[xs[0]]]*(xs[-1]-xs[0]+1)
                if match=='one' and len(xs)==1:out[i]=[r[xs[0]]]*len(r)
                if match=='ends' and r[0] and r[0]==r[-1]:out[i]=[r[0]]*len(r)
                if match=='both_sides' and len(xs)>=2:
                    out[i][:xs[0]]=[r[xs[0]]]*xs[0];out[i][xs[-1]+1:]=[r[xs[-1]]]*(len(r)-xs[-1]-1)
            yield ('line',match,axis),back(frozen(out))
    for mode in ('row','col','cross','diag','radius','frame','fill','left','right','up','down'):
        for overwrite in (True,False):
            out=[list(r) for r in g]
            seen=set()
            def paint(i,j,v):
                if i<0 or i>=h or j<0 or j>=w or g[i][j]:return
                if (i,j) not in seen or overwrite:out[i][j]=v
                seen.add((i,j))
            for i,j in occupied:
                v=g[i][j]
                if mode in ('row','cross','left','right'):
                    for x in range(w):
                        if mode=='left' and x>=j or mode=='right' and x<=j:continue
                        paint(i,x,v)
                if mode in ('col','cross','up','down'):
                    for y in range(h):
                        if mode=='up' and y>=i or mode=='down' and y<=i:continue
                        paint(y,j,v)
                if mode=='diag':
                    for a,b in CROSS:
                        for k in range(1,max(h,w)):paint(i+a*k,j+b*k,v)
                if mode=='radius':
                    for a,b in PLUS+CROSS:paint(i+a,j+b,v)
            if mode in ('fill','frame'):
                for v in sorted(set(flatten(g))-{0},reverse=overwrite):
                    i,j,u,z=bbox([(y,x) for y,x in occupied if g[y][x]==v])
                    for y in range(i,u):
                        for x in range(j,z):
                            if mode=='fill' or y in (i,u-1) or x in (j,z-1):paint(y,x,v)
            yield ('lines',mode,overwrite),frozen(out)
    for key,c in feature_color(g):
        if c==0:continue
        for variant in ('same','nonzero','bg','reverse','take'):
            func={'same':lambda v:0 if v==c else v,'nonzero':lambda v:c if v else 0,'bg':lambda v:v or c,
                  'reverse':lambda v:0 if v else c,'take':lambda v:v if v==c else 0}[variant]
            yield (key,variant),tuple(tuple(func(v) for v in row) for row in g)
    # Edge wrap, full-axis repetition and simple motion.
    for axis in range(2):
        a=T(g) if axis else g
        for d in (-2,-1,1,2):
            v=tuple(r[d:]+r[:d] for r in a)
            yield ('wrap',axis,d),T(v) if axis else v
    for diag in (False,True):
        for unicolor in (False,True):
            cells=cc(g,0,diag,unicolor)
            for fill in ('inside','outline','center'):
                out=[list(r) for r in g]
                for c in cells:
                    y,x,u,v=bbox(c)
                    ink={g[i][j] for i,j in c}
                    if len(ink)!=1:continue
                    color=next(iter(ink))
                    for i in range(y,u):
                        for j in range(x,v):
                            if g[i][j]:continue
                            if fill=='inside' or (fill=='center' and i*2==y+u-1 and j*2==x+v-1) or (fill=='outline' and (i in (y,u-1) or j in (x,v-1))):out[i][j]=color
                yield ('cc_fill',diag,unicolor,fill),frozen(out)
def emit(g,kind):
    if kind=='same':
        yield from same(g)
    if kind=='smaller':
        yield from boxes(g)
        yield from panels(g)
    h,w=shape(g)
    if kind=='larger':
        for block in (2,3,4):
            for axis in (0,1):
                a=g if axis==0 else T(g)
                if len(a)*block>30:continue
                for j,b in enumerate(sym(a)):
                    if shape(a)!=shape(b):continue
                    for rev in (True,False):
                        z=tuple(row for k in range(block) for row in (b if k%2==int(rev) else a))
                        yield ('repeat',axis,j,block,rev),T(z) if axis else z
            if max(w,h)*block<=30:
                for op in (0,1,2):
                    rows=[]
                    for y in range(h*block):
                        line=[]
                        for x in range(w*block):
                            j=y%h;k=x%w
                            if op==1 and (x//w+y//h)%2:k=w-1-k
                            if op==2 and (x//w+y//h)%2:j=h-1-j
                            line.append(g[j][k])
                        rows.append(line)
                    yield ('period',op,block),frozen(rows)
    if kind=='smaller':
        for score,c in feature_color(g):
            for axis in range(2):
                a=T(g) if axis else g
                runs=tuple(row for row in a if any(x!=c for x in row))
                if runs:
                    yield ('strip',score,axis),T(runs) if axis else runs
    for axis in range(2):
        a=T(g) if axis else g
        # Delete repetitions of an entire row or column.
        compact=tuple(r for i,r in enumerate(a) if i==0 or r!=a[i-1])
        if axis:compact=T(compact)
        yield ('unique',axis),compact
        b=T(compact) if not axis else compact
        b=tuple(row for i,row in enumerate(b) if i==0 or row!=b[i-1])
        yield ('unique_both',axis),T(b) if not axis else b

def second(pairs,test_input,budget_ms):
    if len(pairs)<2 or budget_ms<1:return None
    start=time.monotonic()
    deadline=start+.001*budget_ms
    train=[(frozen(x),frozen(y)) for x,y in pairs]
    same_size=all(shape(a)==shape(b) for a,b in train)
    kind='same' if same_size else 'smaller' if len(flatten(train[0][0]))>len(flatten(train[0][1])) else 'larger'
    signatures={}
    for idx,(g,y) in enumerate(train):
        valid={}
        for f,v in emit(g,kind):
            if time.monotonic()>=deadline:return None
            if shape(v)!=shape(y):continue
            if idx and f not in signatures:continue
            cost,mapping=signatures.get(f,(0,{}))
            if v==y and not mapping:valid[f]=(cost,{})
            elif idx==0 or cost:
                cmap=mapping.copy()
                for a,b in zip(flatten(v),flatten(y)):
                    if cmap.setdefault(a,b)!=b:break
                else:
                    if len(cmap)>1:valid[f]=(1,cmap)
        signatures=valid
        if not signatures:return None
    outputs=[]
    for f,v in emit(frozen(test_input),kind):
        if time.monotonic()>=deadline:return None
        if f not in signatures:continue
        cost,table=signatures[f]
        if cost:
            if any(a not in table for row in v for a in row):continue
            v=tuple(tuple(table[a] for a in row) for row in v)
        if 0<max(shape(v))<=30:outputs.append((cost,f,v))
    if not outputs:return None
    rank=min(c for c,k,v in outputs)
    best=[(k,v) for c,k,v in outputs if c==rank]
    if len({v for _,v in best})!=1:return None
    return dict(rule='v6_extra_'+str(best[0][0]),output=[list(r) for r in best[0][1]],elapsed_ms=(time.monotonic()-start)*1000,candidates=len(best))

def solve_arc_cpu(pairs,test_input,budget_ms=180.):
    start=time.monotonic()
    d=simple(pairs,test_input,budget_ms=budget_ms)
    if d is not None:return d
    if not test_input or not test_input[0] or not pairs or any(not g or not g[0] for pair in pairs for g in pair):return None
    return second(pairs,test_input,budget_ms-(time.monotonic()-start)*1000)
