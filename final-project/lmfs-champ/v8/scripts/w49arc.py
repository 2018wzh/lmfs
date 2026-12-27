"""W49 ARC synthesis. Independent scene truth and pure Python solver programs."""
from w44lib import *
import numpy as np
import copy
R=random.Random(49063)
rng=np.random.default_rng(49063)
names='large small rare hollow symmetric rank fall collide align mirror ray diagonal join bridge periodic halfturn bilateral tile xor and or overlay subtract equal stamp count'.split()
posts='expand reflect rim project halo compress'.split()

def orient(x,k):
    return np.rot90(x.T if k&4 else x,k%4)

def turn(k):
    s=' g=[list(r) for r in zip(*g)]\n' if k&4 else ''
    return s+['',' g=[list(r) for r in zip(*g)][::-1]\n',' g=[r[::-1] for r in g[::-1]]\n',' g=[list(r) for r in zip(*g[::-1])]\n'][k%4]

def build(b,c,h):
    a,d,e,m,z=c[:5]
    n=8+h%3
    g=np.zeros((n,n),int)
    o=g.copy()
    if b<=5 or b==25:
        # Three disconnected polyominoes with distinct areas
        shapes=[['11','10'],['111','100'],['111','101','111'] if b==3 else ['111','010','010']]
        if b!=3 and R.randrange(2): shapes[2]=['11','11']
        if len(shapes[2])==2: shapes[1]=['111','110','100']
        colors=[a,a,d] if b==2 else [a,d,e]
        if b==2:R.shuffle(colors)
        if b==25: shapes=shapes[:1+h%3]
        slots=R.sample([(0,0),(0,n-3),(n-3,0),(n-3,n-3)],len(shapes))
        parts=[]
        for j,(s,(x,y)) in enumerate(zip(shapes,slots)):
            p=orient(np.array([list(map(int,r)) for r in s]),R.randrange(8) if b!=4 else R.choice([0,2,5,7]) if j==2 and len(s)==3 else R.choice([0,2]))
            if b==4 and j==2:p=np.array([list(map(int,r)) for r in s])
            i,l=p.shape
            x+=R.randrange(4-i);y+=R.randrange(4-l)
            g[x:x+i,y:y+l]=p*colors[j]
            parts.append((p,x,y))
        sizes=[int(p.sum()) for p,x,y in parts]
        code=""" n=len(g)
 seen=set()
 parts=[]
 for i in range(n):
  for j in range(n):
   if g[i][j] and (i,j) not in seen:
    q=[(i,j)]
    seen.add((i,j))
    for x,y in q:
     for u,v in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
      if 0<=u<n and 0<=v<n and g[u][v] and (u,v) not in seen:
       seen.add((u,v))
       q.append((u,v))
    parts.append(q)
"""
        if b==25:
            t=len(parts)
            o=np.eye(t,dtype=int)*m
            code+=f" t=len(parts)\n g=[[{m} if i==j else 0 for j in range(t)] for i in range(t)]\n"
        elif b==5:
            for p,x,y in parts:o[x:x+len(p),y:y+p.shape[1]]=p*(sorted(sizes).index(p.sum())+1)
            code+=" g=[[0]*n for _ in g]\n for q in parts:\n  for x,y in q:g[x][y]=1+sum(len(s)<len(q) for s in parts)\n"
        else:
            j=[sizes.index(max(sizes)),sizes.index(min(sizes)),colors.index(d),2,2][b]
            p,x,y=parts[j]
            o=p*colors[j]
            code+=" def box(q):\n  x,y=zip(*q)\n  return [r[min(y):max(y)+1] for r in g[min(x):max(x)+1]]\n"
            code+=[" g=box(max(parts,key=len))"," g=box(min(parts,key=len))"," def color(q):return g[q[0][0]][q[0][1]]\n g=box(next(q for q in parts if sum(color(s)==color(q) for s in parts)==1))"," g=next(p for p in map(box,parts) if len(p)==3 and len(p[0])==3 and not p[1][1] and sum(map(sum,p))==8*p[0][0] and p[0][0])"," g=next(p for p in map(box,parts) if all(r==r[::-1] for r in p))"][b]+"\n"
    elif b<=13:
        if b==6:
            g=rng.choice([0,0,0,a,d,e],size=g.shape)
            for j in range(n):
                v=g[:,j];v=v[v>0];o[n-len(v):,j]=v
            code=" g=[list(r) for r in zip(*(sorted(col,key=bool) for col in zip(*g)))]\n"
        elif b==7:
            for j in R.sample(range(n),4):
                i=R.randrange(4,n);g[i,j]=o[i,j]=m
                g[R.randrange(i-1),j]=o[i-1,j]=R.choice([a,d,e])
            code=f""" for j in range(len(g)):
  for i,r in enumerate(g):
   if r[j] and r[j]!={m}:
    k=next(t for t in range(i+1,len(g)) if g[t][j])
    g[k-1][j],r[j]=r[j],0
    break
"""
        elif b==8:
            k=R.randrange(1,n-1);g[0,k]=m
            for i in range(1,n):g[i,R.randrange(n)]=o[i,k]=R.choice([a,d,e])
            code=f" k=g[0].index({m})\n g=[[max(r) if j==k and i else 0 for j in range(len(r))] for i,r in enumerate(g)]\n"
        elif b==9:
            n=9+2*(h%2);k=n//2
            p=rng.choice([0,0,a,d,e],size=(n,k))
            g=np.c_[p,[m]*n,p*0];o=np.c_[p,[m]*n,p[:,::-1]]
            code=f" k=g[0].index({m})\n g=[r[:k+1]+r[:k][::-1] for r in g]\n"
        else:
            step=int(b in (11,13))
            for i in R.sample(range(4 if step else n),3):
                j=0 if step else R.randrange(3);l=R.randrange(3,min(n-i if step else n,n-j))
                v=R.choice([a,d,e]);w=m if b<12 else v
                g[i,j]=v;g[i+step*l,j+l]=w
                for t in range(l):o[i+step*t,j+t]=v
                o[i+step*l,j+l]=w
            code=f""" out=[r[:] for r in g]
 n=len(g)
 for i,r in enumerate(g):
  for j,v in enumerate(r):
   if v and v!={m}:
    for t in range(1,n-j):
     if i+{step}*t>=n or g[i+{step}*t][j+t]:break
     out[i+{step}*t][j+t]=v
 g=out
"""
            if b>=12:code=code.replace('    for t in range(1,n-j):','    if not any(i+'+str(step)+'*t<n and g[i+'+str(step)+'*t][j+t]==v for t in range(1,n-j)):continue\n    for t in range(1,n-j):')
    elif b<=17:
        n=8+2*(h%2);k=n//2
        p=rng.choice([0,a,d,e],size=(n,n))
        if b==14:o=np.tile(p[:3,:3],(4,4))[:n,:n]
        if b==15:o=np.vstack([p[:k],p[:k][::-1,::-1]])
        if b==16:o=np.hstack([p[:,:k],p[:,:k][:,::-1]])
        if b==17:o=np.tile(p[:k,:k],(2,2))
        g=o.copy();i,j=R.randrange(1,k-1),R.randrange(1,k-1)
        g[i-1:i+2,j-1:j+2]=m
        if h%2:g[i,:k]=g[:k,j]=m
        expr=['g[i+3 if i<3 else i-3][j]','g[n-i-1][n-j-1]','g[i][n-j-1]','g[i+n//2][j]'][b-14]
        if b==14:expr='g[i+3*((n-1-i)//3)][j]'
        code=f" n=len(g)\n g=[[{expr} if v=={m} else v for j,v in enumerate(r)] for i,r in enumerate(g)]\n"
    elif b<=23:
        n=4+h%3
        x,y=rng.choice([0,0,a,d,e],size=(2,n,n))
        g=np.c_[x,[m]*n,y[:,::-1]]
        o=[np.where((x>0)^(y>0),x+y,0),np.where(x*y,z,0),np.where(x+y,z,0),np.where(x,x,y),np.where(y,0,x),np.where(x==y,x,0)][b-18]
        expr=['(x or y) if not x*y else 0',f'{z} if x*y else 0',f'{z} if x+y else 0','x or y','0 if y else x','x if x==y else 0'][b-18]
        code=f" n=len(g)\n g=[[{expr} for x,y in zip(r[:n],r[::-1])] for r in g]\n"
    else:
        n=10;g=np.zeros((n,n),int);o=g.copy()
        p=rng.choice([0,a,d],size=(3,3));p[1,1]=e;g[:3,:3]=p
        for i,j in R.sample([(1,6),(5,2),(5,7),(8,4),(8,8)],2+h%3):
            g[i,j]=m;o[i-1:i+2,j-1:j+2]=p
        code=f""" out=[[0]*len(g) for r in g]
 for i,r in enumerate(g):
  for j,v in enumerate(r):
   if v=={m}:
    for t in range(3):out[i+t-1][j-1:j+2]=g[t][:3]
 g=out
"""
    return g,o,code

def finish(o,l,z):
    h,w=o.shape
    if l==0:return o.repeat(2,0).repeat(2,1)," g=[[v for v in r for _ in range(2)] for r in g for _ in range(2)]\n"
    if l==1:return np.hstack((o,o[:,::-1]))," g=[r+r[::-1] for r in g]\n"
    if l==2:return np.pad(o,1,constant_values=z),f" r=[{z}]*(len(g[0])+2)\n g=[r]+[[{z}]+s+[{z}] for s in g]+[r[:]]\n"
    if l==3:
        return np.where(np.arange(w)<(o>0).sum(1)[:,None],z,0),f" g=[[{z} if j<sum(map(bool,r)) else 0 for j in range(len(r))] for r in g]\n"
    if l==4:
        p=np.pad(o,1)
        return np.where(o,o,z*((p[2:,1:-1]+p[:-2,1:-1]+p[1:-1,2:]+p[1:-1,:-2])>0)),f""" h,w=len(g),len(g[0])
 g=[[v or {z}*any(g[x][y] for x,y in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)) if 0<=x<h and 0<=y<w) for j,v in enumerate(r)] for i,r in enumerate(g)]
"""
    return np.array([np.r_[r[r>0],np.zeros((r==0).sum(),int)] for r in o])," g=[sorted(r,key=bool,reverse=True) for r in g]\n"

def main():
    old=list(rows(dest/'v9_gpt_arc_cot.jsonl'))
    seen={r['prompt'] for r in old}
    inputs=set(re.findall(r'(?:INPUT:|--Test Input--)\n([0-9\n]+)', '\n'.join(seen)))
    inputs={x.strip() for x in inputs}
    A=[]
    for b,l in itertools.product(range(26),range(6)):
        # Skip redundant combinations where the last operation would be invisible.
        if (b,l) in [(25,4),(14,5),(15,5),(16,5),(17,5),(8,5),(8,3),(25,5),(25,3),(0,3),(1,3),(2,3),(3,3),(4,3),(3,5),(3,4)]:continue
        for rep in range(14):
            for attempt in range(200):
                c=R.sample(range(1,10),9);k=R.randrange(8)
                pairs=[];keys=set()
                for h in range(4):
                    for trial in range(60):
                        g,o,code=build(b,R.sample(c[:3],3)+c[3:] if b<6 else c,h)
                        t,tail=finish(o,l,c[5])
                        x=orient(g,k).tolist();y=orient(t,k).tolist()
                        key=pp.grid_to_compact(x).strip()
                        if np.any(o) and not np.array_equal(t,o) and key not in inputs and key not in keys:break
                    else:break
                    pairs.append((x,y));keys.add(key)
                if len(pairs)!=4 or len({dump(y) for x,y in pairs[:3]})<2:continue
                target='def transform(grid):\n g=[r[:] for r in grid]\n'+turn(k if k&4 else -k%4)+code+tail+turn(k)+' return g'
                fn=run(target)['transform']
                q='根据示例推断相同的网格变换。\n'
                for i,(x,y) in enumerate(pairs):
                    assert fn(copy.deepcopy(x))==y,(b,l,k,target,x,y)
                    q+=f'--Example {i}--\nINPUT:\n{dump(x)}\nOUTPUT:\n{dump(y)}\n' if i<3 else '--Test Input--\n'+dump(x)
                p=pp.build_arc_program_prompt(q)
                if p in seen or not safe('arc',p,target) or not safe('arc','[GRID]\n'+pp.grid_to_compact(y)+'\n',''):continue
                r=row('arc',names[b]+'_'+posts[l],p,target,test_output=y,verified_pairs=4,d4=k)
                r['bank52_leakage_hits']=0
                A.append(r);seen.add(p);inputs.update(keys);break
            else:raise ValueError((b,l,rep))
        print(b,l,len(A),flush=True)
    R.shuffle(A)
    A=A[:1957]
    path=dest/'v9_gpt_arc_xl.jsonl'
    assert len(A)==1957 and len(old)==575
    assert not check_file_leakage(path.name,A,idx)['bank52_leakage_hits']
    replay=list(batch('programs'));R.shuffle(replay)
    mix=old+A
    for r in replay:
        if r['prompt'] in seen or not safe('arc',r['prompt'],r['target']):continue
        seen.add(r['prompt'])
        mix.append(dict(kind='arc',prefix=r['prompt'].splitlines()[0],prompt=r['prompt'],target=r['target'],bank52_leakage_hits=0))
        if len(mix)==3376:break
    assert len(mix)==3376 and all(r['bank52_leakage_hits']==0 for r in mix)
    assert not check_file_leakage('mix.jsonl',mix,idx)['bank52_leakage_hits']
    R.shuffle(mix)
    for file,data in [(path,A),(V/'status/w49_mix.jsonl',mix)]:
        file.write_bytes(''.join(dump(x)+'\n' for x in data).encode())
        print(file,len(data),sha(file.read_bytes()))
    print(len(set(r['meta']['family'] for r in A)),max(length(r['target']) for r in A))
if __name__=='__main__':main()

