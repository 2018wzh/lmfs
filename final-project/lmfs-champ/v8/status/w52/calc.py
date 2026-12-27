from base import *
from hard import hard
from fractions import Fraction
l=[];seen=set();counts=Counter();reject=Counter()
def add(src,f,q,v,eq,c,y):
    if q in seen:return
    tree=ast.parse(c)
    end=tree.body[-1]
    if isinstance(end,ast.Expr):tree.body[-1]=ast.Assign(targets=[ast.Name(id='result',ctx=ast.Store())],value=end.value)
    body=ast.unparse(ast.fix_missing_locations(tree))
    assert body.splitlines()[-1].startswith('result = '),(f,body)
    code=f'# VARS: {v}\n# EQ: {eq}\n'+body
    z=sb.eval_math_calc(code)
    if z.get('status')!='done' or Fraction(str(z['result']))!=Fraction(y):
        reject[src,f]+=1
        if src=='new':raise ValueError((q,code,y,z))
        return
    if not safe('math',q,code):reject[src,f]+=1;return
    seen.add(q)
    l.append(dict(row('math',f,q,code,source=src),final=str(y)))
    counts[src,f]+=1
eqs=dict(mod='模幂相加再取模',lcm='两类倍数相加减公倍数',committee='选成员后指定队长',probability='异色组合数除以总组合数，约分取分子',recurrence='平移初值后等比递推',system='代入消元求 x，再求 xy',roots='两根立方和等于和的立方减三倍积乘和',area='两向量行列式绝对值',space='坐标差平方求和',work='总工作量除以效率之和，向上取整',paths='全部路径扣除经过禁点的路径',graph='选零个或一个独立集顶点组成三角形')
grid={}
for p,src in [('data_v9_gpt_cot/v9_gpt_math_cot.jsonl','gpt'),('data_gen_v2/math_calc_v2.jsonl','v2')]:
 for x in rows(Path(p)):
    f=x['meta']['family'];q=x['prompt'];c=x['target'];y=x.get('final',x['meta'].get('answer'))
    nums=re.findall(r'-?\d+',q.splitlines()[1])
    names=dict(mod='a b _ c modulus',lcm='_ N a b',committee='k n' if q.startswith('[CALC]\\nChoose') else 'n k',probability='red blue',recurrence='start increment steps',system='a b rhs difference',roots='sumRoots productRoots _',area='x1 y1 x2 y2',space='x1 y1 z1 x2 y2 z2',work='daysA daysB jobs',paths='_ _ x y blockedX blockedY',graph='vertices subset',ballot='right up',caps='total limit',valuation='n base',shifts='rateA rateB rest goal _',cycle='n k',chords='n',digits='_ upper digit divisor',dice='faces _ _ gap',lattice='_ _ width _ _ height',period='_ a0 _ a1 _ factor _ index modulus',coprime='denominator _ lowerDen _ upperDen',subset='_ upper mod residue')
    if f=='area':nums=nums[-4:]
    if f=='roots':nums[0]=nums[0].lstrip('-')
    if f in names:assert len(nums)==len(names[f].split()),(f,q,nums)
    v=', '.join(k+'='+a for k,a in zip(names.get(f,'').split(),nums) if k!='_')
    eq=eqs.get(f,c.splitlines()[0].lstrip('# '))
    g=re.findall(r'^\d{3,}$',q,re.M)
    if g:
        v=f'g 为 {len(g)}×{len(g[0])} '+('费用矩阵' if f=='cheapest' else '蓝格掩码')
        grid[f]=eq
    add(src,f,q,v,eq,c,y)
 print(src,len(l),reject,flush=True)
answers={r['id']:r['final'] for r in refs('math')}
for p in sorted((T/'calculation').glob('*.jsonl')):
 for x in rows(p):
    f=x['group_id'][5:]
    if f not in grid:continue
    c=x['target'];g=re.findall(r"'([0-9]{3,})'",c)
    if not g:continue
    label='Entry fees in cents' if f=='cheapest' else '1=blue, 0=white'
    q=pp.build_math_calc_prompt('\n'.join(x['prompt'].splitlines()[1:-1]+([] if f=='cheapest' else [label])+g))
    v=f'g 为 {len(g)}×{len(g[0])} '+('费用矩阵' if f=='cheapest' else '蓝格掩码')
    add('train',f,q,v,grid[f],c,answers[x['id']])
print('train',len(l),reject,flush=True)
for args in hard():
 if counts['new',args[0]]<60:add('new',*args)
print(counts,reject,flush=True)
assert sum(x['meta']['source']=='new' for x in l)>=400
export('math_schema_2k',l)
