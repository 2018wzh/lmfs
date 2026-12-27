"""Independent paired-rule oracle for the delivered 24 ARC items."""
from collections import Counter

def transform(n,grid,wrong=False):
    H,W=len(grid),len(grid[0])
    if n<=8:
        h=H//2 if n==3 else H
        w=W if n==3 else W//(3 if n==8 else 2)
        out=[[0]*w for _ in range(h)]
        for i in range(h):
            for j in range(w):
                a=grid[i][j]
                if n==3:b=grid[-i-1][j]
                elif n==7:b=grid[-i-1][-j-1]
                elif n==2 and not wrong:b=grid[i][-j-1]
                else:b=grid[i][w+1+j]
                if n==1:v=a if wrong or b else 0
                elif n==2:v=a if b==0 else 0
                elif n==3:v=a if a else b
                elif n==4:v=b or a
                elif n==5:v=3 if a==0 and (wrong or b==0) else 0
                elif n==6:v=a if b and (wrong or a==b) else 0
                elif n==7:v=a if not b else 4 if wrong or not a else 0
                else:
                    c=grid[i][2*w+2+j]
                    v=7 if sum(bool(x) for x in (a,b,c if not wrong else 0))>=2 else 0
                if a and b and not wrong and n in (3,4):v=0 if n==3 else 8
                out[i][j]=v
        return out
    if n<=16:
        out=[r[:] for r in grid]
        def adj(i,j):
            return {(i-1,j),(i+1,j),(i,j-1),(i,j+1)}
        colors={(i,j):v for i,row in enumerate(grid) for j,v in enumerate(row)}
        pool={p for p,c in colors.items() if c and not(n==12 and c==5)}
        blocks=[]
        while pool:
            p=pool.pop()
            color=colors[p]
            b={p};todo=[p]
            while todo:
                for t in adj(*todo.pop())&pool:
                    if colors[t]==color:
                        pool.remove(t);b.add(t);todo.append(t)
            blocks.append((color,b))
        for color,b in blocks:
            ys,xs=zip(*b)
            lo,hi,L,R=min(ys),max(ys),min(xs),max(xs)
            touched=sum((lo==0,hi==H-1,L==0,R==W-1))
            biggest=max(map(lambda u:len(u[1]),blocks))==len(b)
            if n==9:flag=len(b)==3 if wrong else sum(len(u)==len(b) for _,u in blocks)>1
            elif n==10:flag=touched>0 if wrong else touched==1
            elif n==11:flag=biggest if wrong else any(c==0 and adj(*p)<=b for p,c in colors.items())
            elif n==12:flag=any((max(abs(i-y),abs(j-x)) if wrong else abs(i-y)+abs(j-x))==1 for i,j in b for (y,x),c in colors.items() if c==5)
            elif n==13:flag=(hi-lo==R-L) if wrong else (hi-lo+1)*(R-L+1)==len(b)
            elif n==14:flag=biggest if wrong else all(len(u)<len(b) for c,u in blocks if c==color and u!=b)
            for i,j in b:
                if n==15:flag=j in (L,R) if wrong else len(adj(i,j)&b)==1
                if n==16:flag=(lo<i<hi and L<j<R) if wrong else len(adj(i,j)&b)==4
                if flag:out[i][j]=8
        return out
    if n in (18,22,24):
        w={18:1,22:4,24:W//2}[n]
        left=[row[:w] for row in grid]
        cols=[[x for x in col if x] for col in zip(*left)]
        def dye(i,j):
            if n==18:return left[0 if wrong else i][0]
            if n==22:return left[i][0 if wrong or left[i][1]==9 else -1]
            return cols[j][0] if wrong or cols[j][0]==cols[j][-1] else 0
        return [[dye(i,j) if v else 0 for j,v in enumerate(r[w+1:])] for i,r in enumerate(grid)]
    h={17:2,19:1,20:H//2,21:H//2,23:1}[n]
    order=[v for r in grid[:h] for v in r if v]
    if n==17:lut={1:2,2:3,3:1} if wrong else {a:b for a,b in zip(grid[0],grid[1]) if a}
    if n==20:
        rank=list(dict.fromkeys(order)) if wrong else sorted(set(order),key=order.count,reverse=True)
        lut={c:i+1 for i,c in enumerate(rank)}
    if n==23:
        lut=({order[0]:order[1],order[1]:order[0]} if wrong else {v:order[(i+1)%len(order)] for i,v in enumerate(order)})
    def paint(i,j,v):
        if n==19:return 0 if v==(1 if wrong else grid[0][j]) else v
        if n==21:
            row=[a for a in grid[i] if a]
            return row[0] if wrong else max(set(row),key=row.count)
        return lut.get(v,v)
    return [[paint(i,j,v) if v else 0 for j,v in enumerate(r)] for i,r in enumerate(grid[h+1:])]
