"""V6 small, deterministic ARC DSL. No question IDs, files, learned tables, or test labels."""
from collections import Counter,defaultdict
import time
from functools import partial
from harness.arc_cpu_solver import solve_arc_cpu as simple

PLUS=((-1,0),(1,0),(0,-1),(0,1))
CROSS=((-1,-1),(-1,1),(1,-1),(1,1))
def frozen(grid):
    return tuple(tuple(row) for row in grid)
def shape(grid):
    return len(grid),len(grid[0])
def colors(grid):
    return Counter(c for row in grid for c in row)
def T(grid):return frozen(zip(*grid))
def flip(grid):return tuple(r[::-1] for r in grid)
def rotate(grid):return T(grid[::-1])
def rot2(grid):return flip(grid[::-1])
def sym(grid):
    return (grid,grid[::-1],flip(grid),rot2(grid),T(grid),rotate(grid),T(grid)[::-1],T(rot2(grid)))
def flatten(grid):return tuple(c for row in grid for c in row)
def convert(values,width):
    return tuple(tuple(values[i:i+width]) for i in range(0,len(values),width))

def parts(grid,axis,count,gap):
    g=T(grid) if axis else grid
    h=len(g)
    size,rem=divmod(h-gap*(count-1),count)
    if rem or size<1:return
    if gap:
        sep={v for k in range(1,count) for row in g[k*(size+gap)-gap:k*(size+gap)] for v in row}
        if len(sep)!=1:return
    blocks=[g[k*(size+gap):k*(size+gap)+size] for k in range(count)]
    return [T(x) for x in blocks] if axis else blocks

def overlay(g):
    for axis in range(2):
        for gap in (0,1):
            for count in (2,3):
                blocks=parts(g,axis,count,gap)
                if not blocks:continue
                for order in range(count):
                    bs=blocks[order:]+blocks[:order]
                    a=bs[0]
                    h,w=shape(a)
                    if count==3:
                        # Conditional overlays, e.g. applying AND or XOR to the first two panels under a mask.
                        triples=list(zip(*(flatten(x) for x in bs)))
                        bits={'union':lambda x,y:x or y,'xor':lambda x,y:0 if x and y else x or y,
                              'and':lambda x,y:x if y else 0,'minus':lambda x,y:0 if y else x}
                        for pos,op in bits.items():
                            for neg,off in bits.items():
                                if pos==neg:continue
                                mat=convert([(op if z else off)(x,y) for x,y,z in triples],w)
                                yield 5,('conditional',axis,gap,order,pos,neg),mat
                        continue
                    for spin,b in enumerate(sym(bs[1])):
                        if shape(b)!=(h,w):continue
                        cost=2+int(spin!=0)
                        tag=(axis,gap,order,spin)
                        pairs=list(zip(flatten(a),flatten(b)))
                        for idx,expr in enumerate([lambda x,y:x or y,lambda x,y:x if y else 0,
                                lambda x,y:0 if y else x,lambda x,y:0 if x and y else x or y,
                                lambda x,y:x if x==y else 0,lambda x,y:x if x!=y else 0,
                                lambda x,y:0 if x==y else -1 if x*y else x or y]):
                            yield cost,('color_overlay',idx,*tag),convert([expr(x,y) for x,y in pairs],w)
                        # Binary masks return a canonical indicator. The foreground color is inferred from examples.
                        for idx,expr in enumerate([lambda x,y:not (x or y),lambda x,y:bool(x and y),
                                lambda x,y:bool(x or y),lambda x,y:bool(x)!=bool(y),
                                lambda x,y:bool(x) and not y,lambda x,y:x==y,lambda x,y:x!=y]):
                            yield cost+1,('mask',idx,*tag),convert([int(expr(x,y)) for x,y in pairs],w)
                        if spin:continue
                        for orientation in (0,1):
                            delta=(1,0) if orientation else (0,1)
                            def near(mat,i,j,dis):
                                x=i+dis*delta[0];y=j+dis*delta[1]
                                return mat[x][y] if 0<=x<h and 0<=y<w else 0
                            filled=lambda i,j:near(b,i,j,0) or near(b,i,j,1) or near(b,i,j,-1)
                            yield 4,('dilate',orientation,*tag),tuple(tuple(v if filled(i,j) else 0 for j,v in enumerate(r)) for i,r in enumerate(a))
                            parity=[sum(bool(v) for v in r)%2 for r in (T(b) if orientation else b)]
                            yield 4,('axis_parity',orientation,*tag),tuple(tuple(-1 if v and parity[j if orientation else i] else v for j,v in enumerate(r)) for i,r in enumerate(a))
                        centers={(i,j) for i in range(h) for j in range(w) if (0<i<h-1 and a[i-1][j] and a[i+1][j]) or (0<j<w-1 and a[i][j-1] and a[i][j+1])}
                        yield 4,('bridge',*tag),tuple(tuple(v or (b[i][j] if (i,j) in centers else 0) for j,v in enumerate(r)) for i,r in enumerate(a))

def cc(g,bg,diagonal=False,unicolor=True):
    h,w=shape(g)
    points={(i,j) for i in range(h) for j in range(w) if g[i][j]!=bg}
    out=[]
    while points:
        i,j=points.pop();v=g[i][j];todo=[(i,j)]
        for x,y in todo:
            for a,b in (PLUS+CROSS if diagonal else PLUS):
                p=x+a,y+b
                if p in points and (not unicolor or g[p[0]][p[1]]==v):
                    points.remove(p);todo.append(p)
        out.append(set(todo))
    return out

def component_ops(g):
    h,w=shape(g)
    for diagonal,uni in ((False,True),(True,True),(False,False),(True,False)):
        groups=cc(g,0,diagonal,uni)
        if not groups:continue
        sizes=Counter(len(c) for c in groups)
        masks=defaultdict(set)
        for obj in groups:
            xs,ys=zip(*obj);x,X,y,Y=min(xs),max(xs),min(ys),max(ys)
            r,c=X-x+1,Y-y+1
            box=tuple(row[y:Y+1] for row in g[x:X+1])
            size=len(obj)
            border=x==0 or y==0 or X==h-1 or Y==w-1
            checks={'largest':size==max(sizes),'smallest':size==min(sizes),
                'inner':not border,'edge':border,'solid':r*c==size,'square':r==c and r*c==size,
                'hollow':r*c!=size,'bent':min(r,c)>1,'line':min(r,c)==1,'unique_size':sizes[size]==1,
                'odd':size%2==1,'even':size%2==0}
            extra={f'size_{size}':True,f'filled_{r}_{c}':size==r*c,f'bent_{size}':min(r,c)>1}
            if not diagonal and uni:checks.update(extra)
            for label,valid in checks.items():
                key=('object',diagonal,uni,label)
                masks[key] # preserve empty sets
                if not valid:continue
                masks[key].update(obj)
                if label in ('largest','smallest','unique_size','inner','hollow','square') and size>1:
                    if sum(1 for o in groups if len(o)==size)==1 and label in ('largest','smallest'):
                        for op,mat in enumerate(sym(box)):
                            yield 3+(op>0),('extract',label,diagonal,uni,op),mat
            if not diagonal and uni:
                around={(i+a,j+b) for i,j in obj for a,b in PLUS if 0<=i+a<h and 0<=j+b<w and (i+a,j+b) not in obj}
                neighbor=Counter(g[i][j] for i,j in around if g[i][j])
                for color,num in neighbor.items():
                    masks[('touch',color,num)].update(obj)
                if r%2==1 and c%2==1:
                    mid=(x+X)//2,(y+Y)//2
                    if mid in obj:masks[('center',)].add(mid)
                for i,j in obj:
                    ns=[(i+a,j+b) for a,b in PLUS if (i+a,j+b) in obj]
                    same_diag=any(0<=i+a<h and 0<=j+b<w and g[i+a][j+b]==g[i][j] for a,b in CROSS)
                    masks[('degree',len(ns))].add((i,j))
                    masks[('degree_diag',len(ns),same_diag)].add((i,j))
                    if len(ns)==1 and any((ns[0][0]+a,ns[0][1]+b) in obj and ns[0][0]+a!=i and ns[0][1]+b!=j for a,b in PLUS):
                        masks[('corner_tip',)].add((i,j))
        # Pass mask sets to the caller. Color substitution uses only labels revealed in public examples.
        for k,v in masks.items():
            if v:
                yield 4,('paint',*k),v

def same_size(g):
    h,w=shape(g)
    for orientation in range(4):
        a=(g,T(g),g[::-1],T(g)[::-1])[orientation]
        down=(lambda a:a) if orientation==0 else T if orientation==1 else lambda a:a[::-1] if orientation==2 else T(a[::-1])
        for mode in ('gravity','source','between','through','axis_one','span'):
            data=[]
            for line in a:
                q=[i for i,x in enumerate(line) if x]
                r=list(line)
                if mode=='gravity':
                    r=[line[i] for i in q]+[0]*(len(line)-len(q))
                elif q:
                    if mode=='source':
                        r=[line[q[0]] if i>=q[0] else 0 for i in range(len(line))]
                    if mode=='axis_one' and len(q)==1:
                        r=[line[q[0]]]*len(line)
                    if mode=='through':
                        prev=0
                        for j,x in enumerate(line):
                            prev=x or prev
                            r[j]=prev
                    if mode=='between':
                        for u,v in zip(q,q[1:]):
                            if line[u]==line[v]:r[u:v]=[line[u]]*(v-u)
                    if mode=='span' and len(q)>1:
                        r[q[0]:q[-1]+1]=[line[q[0]]]*(q[-1]-q[0]+1)
                data.append(tuple(r))
            yield 2,(mode,orientation),down(tuple(data))
    for axis,sy in enumerate(sym(g)):
        if shape(sy)==(h,w) and axis:
            yield 2,('combine',axis),tuple(tuple(a or b for a,b in zip(r,s)) for r,s in zip(g,sy))
    for dx,dy in PLUS+CROSS:
        for n in (1,2,3):
            # A shift and a cyclic shift often agree when the examples have a clear
            # margin. Give both the same cost so conflicting predictions abstain.
            moved=tuple(tuple(g[(i-dx*n)%h][(j-dy*n)%w] for j in range(w)) for i in range(h))
            yield 2,('wrap',dx,dy,n),moved
            for extend in (False,True):
                out=[list(r) for r in g] if extend else [[0]*w for _ in range(h)]
                for i,r in enumerate(g):
                    for j,v in enumerate(r):
                        x=i+dx*n;y=j+dy*n
                        if v and 0<=x<h and 0<=y<w:out[x][y]=v
                yield 2+int(extend),('shift',dx,dy,n,extend),frozen(out)
    occupied=[(i,j) for i,r in enumerate(g) for j,v in enumerate(r) if v]
    for span in (0,1):
        for mode in ('all','same'):
            a=[list(r) for r in g]
            for dx,dy in ((0,1),(1,0))+( ((1,1),(1,-1)) if span else ()):
                for i,j in occupied:
                    x,y=i+dx,j+dy
                    while 0<=x<h and 0<=y<w and not g[x][y]:x+=dx;y+=dy
                    if x<h and 0<=y<w and (mode=='all' or g[i][j]==g[x][y]):
                        while (x-dx,y-dy)!=(i,j):
                            x-=dx;y-=dy
                            a[x][y]=g[i][j]
            yield 3,('join',span,mode),frozen(a)
    for bg in {0,colors(g).most_common(1)[0][0]}:
        cells={(i,j) for i in range(h) for j in range(w) if g[i][j]==bg}
        outside={(i,j) for i,j in cells if i in (0,h-1) or j in (0,w-1)}
        edge=list(outside)
        for x,y in edge:
            for dx,dy in PLUS:
                z=(x+dx,y+dy)
                if z in cells and z not in outside:outside.add(z);edge.append(z)
        yield 2,('paint','holes',bg),cells-outside
    for relation in ('diag','side','both'):
        steps=CROSS if relation=='diag' else PLUS if relation=='side' else PLUS+CROSS
        out=[list(r) for r in g]
        for i,j in occupied:
            for dx,dy in steps:
                a,b=i+dx,j+dy
                if 0<=a<h and 0<=b<w and not g[a][b]:out[a][b]=g[i][j]
        yield 3,('spread',relation),frozen(out)

def palette_ops(g):
    # Palette maps are derived from headers inside the input grid.
    for axis in (0,1):
        a=g if not axis else T(g)
        back=T if axis else lambda x:x
        h,w=shape(a)
        for y in range(1,min(6,h-1)):
            if len(set(a[y]))!=1:continue
            rows=a[y+1:]
            head=a[:y]
            for selector in ('first','last','majority','active'):
                paint=[]
                for col in zip(*head):
                    if selector=='majority':v=Counter(col).most_common(1)[0][0]
                    elif selector=='first':v=col[0]
                    elif selector=='last':v=col[-1]
                    else:v=col[0] if col[-1] else paint[-1] if paint else 0
                    paint.append(v)
                yield 3,('column',axis,y,selector),back(tuple(tuple(c if x else 0 for x,c in zip(r,paint)) for r in rows))
            if y>=2:
                for inverse in (False,True):
                    for active in (False,True):
                        if active and y<3:continue
                        keys,vals=head[:2]
                        if inverse:keys,vals=vals,keys
                        mapping={k:v for j,(k,v) in enumerate(zip(keys,vals)) if k and (not active or head[-1][j])}
                        a1=rows
                        for count in (1,2):
                            a1=tuple(tuple(mapping.get(x,x) for x in r) for r in a1)
                            yield 3+int(active)+count-1,('map',axis,y,inverse,active,count),back(a1)
                for k in (0,1):
                    switches=head[k];vals=head[1-k]
                    if sum(bool(x) for x in switches)!=1:continue
                    j=next(i for i,v in enumerate(switches) if v)
                    for step in (-1,1):
                        repl={vals[j]:vals[(j+step)%w]}
                        yield 4,('cycle',axis,y,k,step),back(tuple(tuple(repl.get(x,x) for x in r) for r in rows))
        for y in range(1,min(h-1,5)):
            for x in range(1,min(w-1,5)):
                if len(set(a[y]))!=1 or len({r[x] for r in a})!=1:continue
                palette=set(v for r in a[y+1:] for v in r[x+1:] if v)
                for key in sorted(palette):
                    yield 4,('legend',axis,y,x,key),back(tuple(tuple((r[0] if v==key else a[0][j]) if v else 0 for j,v in enumerate(r) if j>x) for r in a[y+1:]))

def extra_rules(g,same):
    if same:
        yield from same_size(g)
    yield from component_ops(g)
    if not same:
        yield from overlay(g)
        yield from palette_ops(g)

def make_grid(g,key,value):
    if key[0]=='paint':
        return tuple(tuple(-1 if (i,j) in value else v for j,v in enumerate(r)) for i,r in enumerate(g))
    return value

def align(key,grid,gold):
    if not grid or shape(grid)!=shape(gold):return None
    table={}
    for p,q in zip(flatten(grid),flatten(gold)):
        if p==-1 or key[0]=='mask':
            if table.setdefault(p,q)!=q:return None
        elif p!=q:return None
    return table

def added_solver(pairs,test_input,budget_ms=125):
    if len(pairs)<2 or not test_input:return None
    start=time.monotonic()
    deadline=start+budget_ms*.001
    train=[(frozen(a),frozen(b)) for a,b in pairs]
    same=all(shape(a)==shape(b) for a,b in train)
    if same:train.sort(key=lambda p:p[0]==p[1])
    if all(a==b for a,b in train):return None
    pool={}
    for no,(a,b) in enumerate(train):
        options={};found=set()
        for cost,key,v in extra_rules(a,same):
            if time.monotonic()>=deadline:return None
            if no and key not in pool:continue
            found.add(key)
            grid=make_grid(a,key,v)
            table=align(key,grid,b)
            if table is None:continue
            last=pool.get(key,(cost,{}))[1]
            if any(x in last and last[x]!=y for x,y in table.items()):continue
            options[key]=(cost,{**last,**table})
        if no and a==b:
            for key,item in pool.items():
                if key[0]=='paint' and key not in options and key[1] not in ('holes',):
                    # Only allow absence of a predicate, not a failed transformation.
                    if key not in found:options[key]=item
        pool=options
        if not pool:return None
    g=frozen(test_input)
    answers=[]
    for cost,key,v in extra_rules(g,same):
        if time.monotonic()>=deadline:return None
        if key not in pool:continue
        grid=make_grid(g,key,v)
        table=pool[key][1]
        if any((x==-1 or key[0]=='mask') and x not in table for r in grid for x in r):continue
        result=tuple(tuple(table.get(x,x) for x in r) for r in grid)
        if not result or not result[0] or len(result)>30 or len(result[0])>30:continue
        answers.append((cost,key,result))
    if not answers:return None
    rank=min(x[0] for x in answers)
    best=[(k,v) for n,k,v in answers if n==rank]
    if len(set(v for k,v in best))!=1:return None
    return {'rule':'v6_'+str(best[0][0]),'output':[list(r) for r in best[0][1]],'elapsed_ms':(time.monotonic()-start)*1e3,'candidates':len(pool)}

def solve_arc_cpu(pairs,test_input,budget_ms=180):
    start=time.monotonic()
    r=simple(pairs,test_input,budget_ms=min(50,budget_ms))
    if r is not None:return r
    rem=budget_ms-(time.monotonic()-start)*1000
    return added_solver(pairs,test_input,rem) if rem>1 else None
