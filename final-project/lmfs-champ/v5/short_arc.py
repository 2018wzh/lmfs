"""Short independent solutions for the 256-token ARC decoding budget."""
def compact(n):
    if n==15:
        return """def transform(grid):
    a={(i,j):v for i,r in enumerate(grid) for j,v in enumerate(r)}
    b=[r[:] for r in grid]
    for (i,j),v in a.items():
        if v and sum(a.get(p)==v for p in [(i-1,j),(i+1,j),(i,j-1),(i,j+1)])==1:
            b[i][j]=8
    return b"""
    if n==16:
        return """def transform(grid):
    a=[r[:] for r in grid]
    for i in range(1,len(grid)-1):
        for j in range(1,len(grid[0])-1):
            v=grid[i][j]
            if v and grid[i+1][j]==grid[i-1][j]==grid[i][j+1]==grid[i][j-1]==v:
                a[i][j]=8
    return a"""
    assert 9<=n<=14
    cond={
        9:'sum(len(u)==len(b) for u in groups)>1',
        10:'(min(y)==0)+(max(y)==len(grid)-1)+(min(x)==0)+(max(x)==len(grid[0])-1)==1',
        11:'any(v==0 and set(adj(i,j))<=b for (i,j),v in a.items())',
        12:'any(a.get(p)==5 for i,j in b for p in adj(i,j))',
        13:'len(b)==(max(y)-min(y)+1)*(max(x)-min(x)+1)',
        14:'all(len(u)<len(b) for u in groups if u!=b and a[next(iter(u))]==a[next(iter(b))])',
    }[n]
    var='        y,x=zip(*b)\n' if n in (10,13) else ''
    test='v not in (0,5)' if n==12 else 'v'
    return f"""def transform(grid):
    a={{(i,j):v for i,r in enumerate(grid) for j,v in enumerate(r)}}
    left={{p for p,v in a.items() if {test}}}
    def adj(i,j):
        return (i-1,j),(i+1,j),(i,j-1),(i,j+1)
    groups=[]
    while left:
        q=[left.pop()]
        for p in q:
            for t in adj(*p):
                if t in left and a[t]==a[p]:
                    q.append(t)
                    left.remove(t)
        groups.append(set(q))
    out=[r[:] for r in grid]
    for b in groups:
{var}        if {cond}:
            for i,j in b:out[i][j]=8
    return out"""
