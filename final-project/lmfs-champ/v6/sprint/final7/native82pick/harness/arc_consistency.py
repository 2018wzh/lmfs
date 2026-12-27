"""Additional small ARC hypotheses. No IDs or external data, never overrides a previously certified grid."""
from __future__ import annotations
from collections import Counter,defaultdict
import time
from harness.arc_objects import solve_arc_cpu as prior
from harness.arc_v6 import frozen,T,shape,cc,PLUS,CROSS,flatten
def patterns(a):
    # Across all demonstrations, a finite feature table can only handle cells whose keys were actually seen.
    h,w=shape(a)
    rows=[Counter(r)for r in a];cols=[Counter(c)for c in T(a)]
    counts=Counter(flatten(a));rank={n:k for k,n in enumerate(sorted(set(counts.values())))}
    freq=sorted(counts,key=counts.get,reverse=True)
    nonzero=[x for x in freq if x]
    lines=defaultdict(list)
    if not nonzero:return
    for i,row in enumerate(a):
        for j,x in enumerate(row):
            rp=rows[i];cp=cols[j]
            dirs=[]
            for dy,dx in PLUS+CROSS:
                y,z=i+dy,j+dx
                while 0<=y<h and 0<=z<w and not a[y][z]:y+=dy;z+=dx
                dirs.append(a[y][z]if 0<=y<h and 0<=z<w else 0)
            ns=[a[i+dy][j+dx] if 0<=i+dy<h and 0<=j+dx<w else -1 for dy,dx in PLUS+CROSS]
            connected=[dirs[k] if dirs[k]==dirs[k+1]else 0 for k in (0,2)]
            diag=bool(dirs[4] and dirs[4]==dirs[7]) or bool(dirs[5] and dirs[5]==dirs[6])
            total=lambda d:sum(v for k,v in d.items()if k!=0)
            lines['count'].append((bool(x),rank[counts[x]]))
            lines['degree'].append((x,ns[:4].count(x)))
            lines['edge'].append((x,(i==0)+(i==h-1)+(j==0)+(j==w-1)))
            lines['hline'].append((x,total(rp)))
            lines['vline'].append((x,total(cp)))
            lines['cross'].append((x,bool(total(rp)),bool(total(cp))))
            lines['sum'].append((x,total(rp)+total(cp)))
            lines['rank'].append((x,rp[x],cp[x]))
            lines['parity'].append((x,(i+j)%2))
            lines['axial'].append((x,bool(connected[0]),bool(connected[1])))
            lines['colour_links'].append((x,connected[0],connected[1]))
            lines['ink_links'].append((x,all(dirs[:2]),all(dirs[2:4]),diag))
            lines['at_border'].append((x,0 if i not in (0,h-1) else 1,0 if j not in (0,w-1)else 1))
            for label,values in [('orth',ns[:4]),('diag',ns[4:]),('all',ns)]:
                lines[label+'_color'].append((x,tuple(sorted(set(values)-{-1,0}))))
                lines[label+'_sum'].append((x,sum(n>0 for n in values)))
                lines[label+'_counts'].append((bool(x),tuple(sorted(Counter(n for n in values if n>0).values()))))
                lines[label+'_degree'].append((x,sum(n==x for n in values),sum(n>0 for n in values)))
                lines[label+'_mask'].append((bool(x),tuple(n>0 for n in values)))
    for k,t in lines.items():
        if len(set(t))<=40:yield ('pixel',k),t

def rectangle(c):
    y,x=zip(*c);return min(y),min(x),max(y),max(x)
def transform(g):
    h,w=shape(g);palette=Counter(flatten(g))
    for axis in (False,True):
        a=T(g)if axis else g
        def restore(t):return T(t)if axis else tuple(t)
        # Column-major, non-background cells in row-order, or one compressed row per colour count.
        for bg in [0]:
            values=[x for x in palette if x!=bg]
            if not values:continue
            counts=Counter(v for v in flatten(a)if v!=bg)
            for score,key in [('freq',lambda x:counts[x]),('natural',lambda x:x),('position',lambda x:flatten(a).index(x))]:
                if score=='freq'and len(set(counts.values()))!=len(counts):continue
                for rev in (False,True):
                    order=sorted(values,key=key,reverse=rev)
                    yield ('palette',axis,score,rev),restore((tuple(order),))
                    width=max(counts.values())
                    if width<=30:
                        bar=tuple(tuple(c if j<counts[c] else bg for j in range(width)) for c in order)
                        for mirror in (False,True):
                            yield ('histogram',axis,score,rev,mirror),restore(tuple(row[::-1] if mirror else row for row in bar))
            for side in (0,1):
                for op in ('first','last','max','min','frequency','rare'):
                    result=[]
                    for row in a:
                        ink=[x for x in row if x!=bg]
                        if not ink:result.append(bg);continue
                        if op in ('frequency','rare'):
                            f=Counter(ink);m=(max if op=='frequency'else min)(f.values())
                            choices=[c for c in f if f[c]==m]
                            if len(choices)!=1:break
                            v=choices[0]
                        else:v={'first':ink[0],'last':ink[-1],'max':max(ink),'min':min(ink)}[op]
                        result.append(v)
                    if len(result)!=len(a):continue
                    if side:result=result[::-1]
                    yield ('project',axis,side,op),restore(tuple((v,)for v in result))
                    yield ('spread',axis,side,op),restore(tuple((v,)*len(a[0])for v in result))
        for k in range(1,min(len(a),10)):
            if len(a)<2*k:break
            if all(row==a[i%k]for i,row in enumerate(a)):
                yield ('repeat_unit',axis,k),restore(a[:k])
                for n in (1,2,3,4,5):
                    if len(a)+n<=30:yield ('continue',axis,k,n),restore(tuple(a[i%k]for i in range(len(a)+n)))
    for diag in [False,True]:
        components=cc(g,0,diag,True)
        if not 1<=len(components)<=40:continue
        boxes=[rectangle(c)for c in components]
        colors=[g[i][j]for i,j in map(min,components)]
        for what in ('fill','outside','inside','corners','center'):
            canvas=[list(r)for r in g];conflict=False
            for (y,x,b,r),c in zip(boxes,colors):
                if what=='outside':
                    if x==0 or y==0 or b+1==h or r+1==w:continue
                    x-=1;y-=1;b+=1;r+=1
                for i in range(y,b+1):
                    for j in range(x,r+1):
                        edge=i in (y,b)or j in (x,r)
                        if what=='inside'and edge:continue
                        if what=='outside'and not edge:continue
                        if what=='corners'and not(i in (y,b)and j in(x,r)):continue
                        if what=='center'and (i*2!=y+b or j*2!=x+r):continue
                        if g[i][j]:continue
                        if canvas[i][j] and canvas[i][j]!=c:conflict=True;break
                        canvas[i][j]=c
                    if conflict:break
                if conflict:break
            if not conflict:yield ('boxes',diag,what),frozen(canvas)
        # Group connectivity without a fixed choice of marker colour.
        if len(components)<2:continue
        for direction in range(4):
            dy,dx=PLUS[direction]
            for pick in ('single','multiple','all'):
                out=[list(r)for r in g]
                for c in components:
                    if pick=='single'and len(c)>1 or pick=='multiple'and len(c)==1:continue
                    for i,j in sorted(c):
                        y,x=i+dy,j+dx
                        while 0<=y<h and 0<=x<w and not g[y][x]:
                            if not out[y][x]:out[y][x]=g[i][j]
                            y+=dy;x+=dx
                yield ('line',diag,direction,pick),frozen(out)

def extra(pairs,test,end):
    if len(pairs)<2 or all(x==y for x,y in pairs):return
    train=[(frozen(x),frozen(y))for x,y in pairs]
    same=all(shape(x)==shape(y)for x,y in train)
    candidates={};seen={}
    for index,(g,y)in enumerate(train):
        if time.monotonic()>=end:return
        fits={};new_seen={}
        for k,pattern in transform(g):
            if time.monotonic()>=end:return
            if index and k not in candidates:continue
            if pattern==y:fits[k]=None
        if same:
            gold=flatten(y)
            for k,features in patterns(g):
                if time.monotonic()>=end:return
                if index and k not in candidates:continue
                table=candidates.get(k,{}).copy()
                for key,expected in zip(features,gold):
                    if table.setdefault(key,expected)!=expected:break
                else:
                    fits[k]=table
                    count=seen.get(k,Counter()).copy();count.update(set(features))
                    new_seen[k]=count
        if not fits:return
        candidates=fits;seen=new_seen
    result={};g=frozen(test);h,w=shape(g)
    for k,z in transform(g):
        if time.monotonic()>=end:return
        if k in candidates and max(shape(z))<=30:result[k]=z
    if same and any(k[0]=='pixel'for k in candidates):
        for k,keys in patterns(g):
            if time.monotonic()>=end:return
            if k not in candidates:continue
            table=candidates[k]
            if not all(f in table for f in keys):continue
            if any(seen[k][f]<2 and orig!=table[f] for orig,f in zip(flatten(g),keys)):continue
            pred=[table[f]for f in keys]
            result[k]=tuple(tuple(pred[i:i+w])for i in range(0,len(pred),w))
    if not result or len(set(result.values()))!=1 or time.monotonic()>=end:return
    key=next(iter(result))
    return dict(rule='agreement_'+key[0]+'_'+str(key[1]),output=[list(row)for row in result[key]],candidates=len(result))

def solve_arc_cpu(pairs,test_input,budget_ms=180):
    t=time.monotonic()
    v=prior(pairs,test_input,budget_ms=budget_ms)
    if v is not None:return v
    if (budget_ms-(time.monotonic()-t)*1000)<10 or len(pairs)<2:return
    if any(not g or not g[0] or max(shape(g))>30 or any(len(r)!=len(g[0])or any(type(x)is not int or not 0<=x<=9 for x in r)for r in g)
           for g in [test_input]+[x for p in pairs for x in p]):return
    r=extra(pairs,test_input,t+budget_ms/1000)
    if r is not None:r['elapsed_ms']=round(1000*(time.monotonic()-t),3)
    return r
