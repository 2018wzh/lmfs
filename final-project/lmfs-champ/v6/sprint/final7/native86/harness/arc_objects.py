"""Try additional relational programs only when no previous solver certified a grid.
All training pairs must agree and the test prediction must be unambiguous.
"""
from collections import Counter,defaultdict
from itertools import groupby
import time
from harness.arc_v6 import cc,colors,frozen,shape,flatten,T,sym,PLUS,CROSS
from harness.arc_relations import solve_arc_cpu as baseline

def _masks(g):
    h,w=shape(g)
    hist=colors(g)
    # A palette rank never breaks ties by an arbitrary colour index.
    mode=max(hist,key=hist.get)
    bgs=[0]
    if mode and hist[mode]>h*w/2:bgs.append(mode)
    for bg in bgs:
        if bg not in hist:continue
        spec='zero' if not bg else 'mode'
        for diag in (False,True):
            for uniform in (True,False):
                parts=cc(g,bg,diag,uniform)
                if not 1<=len(parts)<=70:continue
                props=[]
                for obj in parts:
                    ys,xs=zip(*obj)
                    top,bot,left,right=min(ys),max(ys),min(xs),max(xs)
                    rows,cols=bot-top+1,right-left+1
                    pts=frozenset((i-top,j-left)for i,j in obj)
                    boundary=sum((i+y,j+x)not in obj for i,j in obj for y,x in PLUS)
                    edge=sum((top==0,bot==h-1,left==0,right==w-1))
                    d=dict(size=len(obj),height=rows,width=cols,box=rows*cols,
                           blanks=rows*cols-len(obj),perimeter=boundary,edge=edge,
                           pigments=len({g[i][j]for i,j in obj}),ratio=(rows>cols)-(cols>rows))
                    props.append((obj,d,pts))
                features=['size','height','width','box','blanks','perimeter','edge','pigments','ratio']
                ranks={f:{v:j for j,v in enumerate(sorted({d[f]for _,d,_ in props}))}for f in features}
                totals=Counter(p for _,_,p in props)
                propsets=defaultdict(dict)
                for obj,d,p in props:
                    key=('component',spec,diag,uniform)
                    for f in features:
                        rank=ranks[f][d[f]]
                        ops={f:d[f]}
                        if len(ranks[f])>1 and f not in ('edge','ratio','pigments'):
                            ops[f+'_rank']=rank
                            ops[f+'_reverse']=len(ranks[f])-rank-1
                        for name,x in ops.items():
                            propsets[key+(name,)].update(dict.fromkeys(obj,('value',x)))
                    propsets[key+('repeated',)].update(dict.fromkeys(obj,('value',totals[p]>1)))
                    propsets[key+('parity',)].update(dict.fromkeys(obj,('value',len(p)%2)))
                    propsets[key+('rectangular',)].update(dict.fromkeys(obj,('value',d['blanks']==0)))
                for feature,pts in propsets.items():yield feature,pts
        for dirs in (PLUS,PLUS+CROSS):
            # Count only neighbours, never the centre cell.
            inside=defaultdict(dict)
            for i,row in enumerate(g):
                for j,v in enumerate(row):
                    ns=[g[i+a][j+b]for a,b in dirs if 0<=i+a<h and 0<=j+b<w]
                    for name,value in [('degree',len(ns)-ns.count(bg)),('same',ns.count(v)),('diversity',len(set(ns)-{bg}))]:
                        inside[name,v==bg][i,j]=('value',value)
            for (name,is_bg),mask in inside.items():yield ('local',spec,len(dirs),name,is_bg),mask

def collapse(g):
    h,w=shape(g)
    for axis in (0,1):
        a=T(g)if axis else g
        def restore(a):return T(a)if axis else a
        for op,key in [('run',lambda row:row),('color',lambda row:tuple(sorted(set(row)))),
                       ('ink',lambda row:tuple(bool(v)for v in row))]:
            blocks=[list(block)for _,block in groupby(a,key)]
            for end in (0,-1):
                yield ('shrink',axis,op,end),restore(tuple(b[end]for b in blocks))
        for remove in ('blank','uniform','same'):
            b=tuple(r for r in a if (any(r)if remove=='blank'else len(set(r))>1 if remove=='uniform'else a.count(r)==1))
            if b:yield ('remove',axis,remove),restore(b)
    both=tuple(k for k,_ in groupby(g))
    yield ('runs_both',),T(tuple(k for k,_ in groupby(T(both))))
    # Extract summaries from a grid of panels separated by solid lines.
    for c in set(flatten(g)):
        def runs(a):return [list(group)for is_band,group in groupby(range(len(a)),lambda i:any(x!=c for x in a[i]))if is_band]
        rows,cols=runs(g),runs(T(g))
        if len(rows)*len(cols)<2 or not rows or not cols or (len(rows)==1 and len(rows[0])==h)or(len(cols)==1 and len(cols[0])==w):continue
        if len({len(x)for x in rows})!=1 or len({len(x)for x in cols})!=1:continue
        panels=[[Counter(g[i][j]for i in r for j in s) for s in cols]for r in rows]
        for op in ('majority','ink','minority','unique','constant'):
            def value(b):
                if op=='constant':return next(iter(b))if len(b)==1 else -1
                choices={v:n for v,n in b.items()if op!='ink'or v}
                if not choices:return 0
                target=1 if op=='unique'else (min if op=='minority'else max)(choices.values())
                selected=[v for v,n in choices.items()if n==target]
                return selected[0]if len(selected)==1 else -1
            a=frozen([[value(b)for b in row]for row in panels])
            if min(flatten(a))>=0:yield ('panel',c,op),a

def same_size(g):
    # Translation of an entire row or column pattern into empty cells.
    h,w=shape(g)
    for axis in (0,1):
        a=T(g) if axis else g
        for op in ('both','forward','back','border'):
            out=[]
            for r in a:
                cells=[i for i,x in enumerate(r)if x]
                row=list(r)
                if len(cells)==1:
                    j=cells[0]
                    if op=='both':row=[r[j]]*len(r)
                    if op=='forward':row[j:]=[r[j]]*(len(row)-j)
                    if op=='back':row[:j+1]=[r[j]]*(j+1)
                    if op=='border'and j in (0,len(r)-1):row=[r[j]]*len(r)
                out.append(tuple(row))
            yield ('ray',axis,op),T(out) if axis else tuple(out)
    for bg in (0,):
        for diagonal in (False,True):
            maps=cc(g,bg,diagonal,True)
            if len(maps)<2 or len(maps)>60:continue
            shapes=defaultdict(list)
            for cells in maps:
                ys,xs=zip(*cells)
                p=(min(ys),min(xs))
                normalized=frozenset((i-p[0],j-p[1])for i,j in cells)
                shapes[normalized].append((p,cells))
            for pick in ('first','last','unique','repeated'):
                visible=set()
                for values in shapes.values():
                    if pick in ('first','last'):visible.update((min if pick=='first'else max)(values,key=lambda t:t[0])[1])
                    elif (len(values)==1)==(pick=='unique'):
                        for p,cells in values:visible.update(cells)
                yield ('filter',diagonal,pick),tuple(tuple(v if (i,j)in visible else bg for j,v in enumerate(row))for i,row in enumerate(g))

def learn(pairs,test,deadline):
    if len(pairs)<2:return
    if any(not g or not g[0] or max(shape(g))>30 or any(len(r)!=len(g[0])or any(type(x)is not int or not 0<=x<=9 for x in r) for r in g)
           for g in [test]+[z for ab in pairs for z in ab]):return
    training=[(frozen(x),frozen(y))for x,y in pairs]
    same=all(shape(x)==shape(y)for x,y in training)
    small=all(len(x)>=len(y)and len(x[0])>=len(y[0])for x,y in training)
    if not small or all(x==y for x,y in training):return
    possibilities={}
    outputs={}
    for idx,(x,y) in enumerate(training+[(frozen(test),None)]):
        if time.monotonic()>=deadline:return
        nxt={}
        for key,grid in (same_size(x)if same else collapse(x)):
            if time.monotonic()>=deadline:return
            if idx and key not in possibilities:continue
            if y is None:outputs[key]=grid
            elif grid==y:nxt[key]={}
        if same:
            for key,mask in _masks(x):
                if time.monotonic()>=deadline:return
                if idx and key not in possibilities:continue
                if not mask:continue
                # Unknown feature values make the programme abstain. Untouched cells must match.
                learned=possibilities.get(key,{})
                mapping=dict(learned)
                bad=False
                seen=set()
                result=[]
                for i,row in enumerate(x):
                    vals=[]
                    for j,v in enumerate(row):
                        f=mask.get((i,j))
                        if f is None:
                            if y is not None and v!=y[i][j]:bad=True;break
                            vals.append(v)
                        elif y is None:
                            if f not in mapping:bad=True;break
                            vals.append(mapping[f])
                        else:
                            seen.add(f)
                            if mapping.setdefault(f,y[i][j])!=y[i][j]:bad=True;break
                    if bad:break
                    result.append(tuple(vals))
                if bad:continue
                if y is None:outputs[key]=tuple(result)
                elif len(mapping)<=12:nxt[key]=mapping
        if y is not None:
            if not nxt:return
            possibilities=nxt
    if time.monotonic()>=deadline or not outputs or len(set(outputs.values()))!=1:return
    key=next(iter(outputs))
    return dict(rule='object_relation_'+key[0],output=[list(row) for row in outputs[key]],candidates=len(outputs))

def solve_arc_cpu(pairs,test_input,budget_ms=180):
    then=time.monotonic()
    result=baseline(pairs,test_input,budget_ms=budget_ms)
    if result is not None:return result
    deadline=then+budget_ms/1000
    if deadline-time.monotonic()<.006:return None
    result=learn(pairs,test_input,deadline)
    if result is not None:result['elapsed_ms']=round(1000*(time.monotonic()-then),3)
    return result
