"""Synthesize novel, independently computed grid transformations."""
from pool import *
from harness.sandbox import SandboxPool
import itertools
rng=random.Random(422741)
g=Gate(HERE/'rules')
def solve(grid,op,axis,side):
    h,w=len(grid),len(grid[0])
    out=[[0 for _ in range(w)] for _ in range(h)]
    for k in range(h if axis==0 else w):
        coords=[(k,j) if axis==0 else (j,k) for j in range(w if axis==0 else h)]
        if side:coords.reverse()
        seq=[grid[i][j] for i,j in coords]
        hot=[i for i,x in enumerate(seq) if x]
        for i,(y,x) in enumerate(coords):
            if not hot:continue
            a,b=hot[0],hot[-1]
            if op=='broadcast':v=seq[a]
            elif op=='trail':v=seq[a] if i>=a else 0
            elif op=='pack':v=seq[hot[i]] if i<len(hot) else 0
            elif op=='mirrorpack':v=seq[hot[-1-i]] if i<len(hot) else 0
            elif op=='span':v=seq[a] if a<=i<=b else 0
            elif op=='count':v=seq[a] if i<len(hot) else 0
            elif op=='delete':v=seq[i] if i!=a else 0
            elif op=='propagate':v=next((seq[j] for j in range(i,-1,-1) if seq[j]),0)
            out[y][x]=v
    return out
programs={
'broadcast':'z = [v[0]] * n',
'trail':'z = [0] * a + [v[0]] * (n-a)',
'pack':'z = v + [0] * (n-len(v))',
'mirrorpack':'z = v[::-1] + [0] * (n-len(v))',
'span':'z = [0]*a + [v[0]]*(b-a+1) + [0]*(n-1-b)',
'count':'z = [v[0]] * len(v) + [0] * (n-len(v))',
'delete':'z = s[:a] + [0] + s[a+1:]',
'propagate':'z = []\n            last = 0\n            for color in s:\n                last = color or last\n                z.append(last)'}
def program(op,axis,side):
    flip='[::-1]' if side else ''
    into='zip(*grid)' if axis else 'grid'
    ret='[list(line) for line in zip(*out)]' if axis else 'out'
    return f"""def transform(grid):
    out = []
    for row in {into}:
        s = list(row){flip}
        n = len(s)
        v = [c for c in s if c]
        z = [0] * n
        if v:
            a = s.index(v[0])
            b = n - 1 - s[::-1].index(v[-1])
            {programs[op]}
        out.append(z{flip})
    return {ret}"""
def grid():
    h,w=rng.randint(5,9),rng.randint(5,10)
    colors=rng.sample(range(1,10),3)
    return [[rng.choice(colors) if rng.random()<.32 else 0 for x in range(w)] for y in range(h)]
with SandboxPool(1) as sb:
    for op,axis,side in itertools.product(programs,[0,1],[0,1]):
        code=program(op,axis,side)
        group='v5_projection_'+op
        for rep in range(16):
            pairs=[]
            while len(pairs)<6:
                a=grid()
                b=solve(a,op,axis,side)
                if a!=b and all(''.join(str(x) for line in t for x in line) not in g.ex['arc_grids'] for t in (a,b)):
                    pairs.append((a,b))
            test,expected=pairs[3]
            res=sb.run_arc_program(code,pairs[:3]+pairs[4:],test)
            assert res.get('test_output')==expected,(op,res.get('status'))
            question='根据输入输出示例推断变换规律。\n--Training Examples--\n'
            for i,(a,b) in enumerate(pairs[:3]):
                question+=f'--Example {i}--\nINPUT:\n{json.dumps(a)}\nOUTPUT:\n{json.dumps(b)}\n'
            question+='--Test Input--\n'+json.dumps(test)
            for prompt,target in [(pp.build_arc_program_prompt(question),code),(pp.build_arc_grid_prompt(question),pp.grid_to_compact(expected))]:
                g.add(row('arc',group,prompt,target,source='v5_procedural',rule=op,axis=axis,side=side,rep=rep,hidden_checks=2,question_id=digest(question)))
g.save()
