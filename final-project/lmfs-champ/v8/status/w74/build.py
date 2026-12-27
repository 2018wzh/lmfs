import sys,json,re,random,ast,math,hashlib,itertools
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer
sys.path.insert(0,'scripts')
from w4gate import idx,hit
from data_factory.audit_v4_harvest import check_file_leakage
from harness import sandbox as sb
tok=Tokenizer.from_file('tmp_mb/tokenizer.json')
def nt(t):return len(tok.encode(t,add_special_tokens=False).ids)
out=Path('data_v10_sft')
out.mkdir(exist_ok=True)
def read(f):return [json.loads(x) for x in Path(f).read_text('utf8').splitlines()]
def clean(r):return not hit(r,idx) and not hit(dict(r,target=r.get('final',r['target'])),idx)
def save(name,l):
 random.shuffle(l)
 p=out/('v10_'+name+'_sft.jsonl')
 assert len(set(x['prompt'] for x in l))==len(l) and all(clean(x) for x in l)
 assert not check_file_leakage(p.name,l,idx)['bank52_leakage_hits']
 for x in l:x['bank52_leakage_hits']=0
 p.write_bytes(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in l).encode())
 assert read(p)==l
 print(p,len(l),max(nt(x['target']) for x in l),flush=True)
def grid(t):return [list(map(int,r)) for r in t.splitlines()]
def arc():
 l=[];seen=set()
 for f in ['cot','xl']:
  for r in read('data_v9_gpt_cot/v9_gpt_arc_'+f+'.jsonl'):
   p=r['prompt'];c=r['target'].strip();m=r['meta'];y=m['test_output']
   if not c.startswith('def transform(grid):') or nt(c)>350 or p in seen or not clean(r):continue
   pairs=[(grid(a),grid(b)) for a,b in re.findall(r'INPUT:\n([\d\n]+?)\nOUTPUT:\n([\d\n]+?)\n--',p)]
   if len(pairs)!=p.count('--Example') or len(pairs)+1!=m['verified_pairs']:continue
   t=grid(p.split('--Test Input--\n')[1].split('\n仅')[0])
   z=sb.run_arc_program(c,pairs,t)
   if z.get('test_output')!=y or z.get('passed')!=len(pairs):continue
   seen.add(p)
   r['prompt']=p.replace('仅输出 Python transform(grid) 函数。','首行写测试输出的尺寸 [SIZE] HxW（高x宽），下一行起写 Python transform(grid) 函数。')
   r['target']=f'[SIZE] {len(y)}x{len(y[0])}\n'+c
   m['source']='v9_gpt_arc_'+f
   if clean(r):l.append(r)
 print(Counter(x['meta']['source'] for x in l),sum(x['meta']['verified_pairs'] for x in l))
 assert len(l)>=1500
 save('arc_size_prog',l)
random.seed(74)
if sys.argv[1]=='arc':arc()
def riddles():
 l=[];seen=set();cnt=Counter()
 def add(f,q,c,v,u):
  p='[RIDDLE]\n'+q
  a=('第' if f=='exchange' else '')+str(v)+u
  r=dict(kind='riddle',prefix='[RIDDLE]',prompt=p,target='```python\n'+c+'\n```\n'+a,final=a,meta=dict(family=f,source='ecnu-max+rules' if f in ('queue','clock','weight','age','interval') else 'rules'))
  if p in seen or cnt[f]>=75 or not clean(r):return
  assert sb.eval_math_calc(c).get('result')==v
  l.append(r);seen.add(p);cnt[f]+=1
 R=random.randint
 for i in range(500):
  p,q=R(2,55),R(2,55)
  add('queue',random.choice([f'排队时小明从前数第{p}个，从后数第{q}个，这一队一共有多少人？',f'小朋友们排成一列做操，小红从前数排第{p}，从后数排第{q}，这列一共有多少个小朋友？']),f'# 自己只算一次\nresult = {p} + {q} - 1',sum([p-1,1,q-1]),'人')
  a,b=random.sample(range(2,13),2);s=R(2,8);t=(a-1)*s
  add('clock',random.choice(['挂钟','广场上的大钟'])+f'敲{a}下用了{t}秒，每两声间隔相同，从第一声到最后一声计时。照这样敲{b}下要用几秒？',f'gap = {t} // ({a} - 1)\nresult = gap * ({b} - 1)',s*(b-1),'秒')
  n=R(3,160)
  add('weight',f'{n}个看起来一模一样的'+random.choice(['小球','砝码','棋子'])+'中，有一个比其他的轻，其余重量相同。只用一架没有配重的天平，最少称几次就一定能找出偏轻的那个？',f'n = {n}\nresult = 0\nwhile n > 1:\n    n = (n + 2) // 3  # 尽量三等分\n    result += 1',next(j for j in range(9) if 3**j>=n),'次')
  k=R(2,5);t=R(1,9);d=R(23//(k-1)+1,40//(k-1))*(k-1)
  if d//(k-1)>t:
   add('age',random.choice([f'父亲比孩子大{d}岁，{t}年后父亲的年龄是孩子的{k}倍，孩子现在几岁？',f'今年爸爸比儿子大{d}岁，再过{t}年，爸爸的年龄正好是儿子的{k}倍，儿子今年多少岁？']),f'# 年龄差不变\nresult = {d} // ({k} - 1) - {t}',next(x for x in range(50) if x+d+t==k*(x+t)),'岁')
  s=R(2,12);n=R(6,80)*s
  add('interval',f'在一条长{n}米的路一旁植树，从0米处开始每隔{s}米种一棵，两端都要种，一共要种多少棵树？',f'result = {n} // {s} + 1',len(range(0,n+1,s)),'棵')
  n=R(4,10);moves=[random.sample(range(1,n+1),2) for _ in range(5)]
  pos=R(1,n);arr=list(range(n+1))
  for x,y in moves:arr[x],arr[y]=arr[y],arr[x]
  if arr.index(pos)!=pos:
   add('exchange',f'{n}只杯子排成一行，石子在左起第{pos}只下面。位置从左起按1到{n}编号，按位置依次交换'+ '、'.join(f'{x}和{y}' for x,y in moves)+'号杯，石子跟杯移动。最后在第几只下面？',f'pos = {pos}\n'+''.join(f'if pos == {a}: pos = {b}\nelif pos == {b}: pos = {a}\n' for a,b in moves)+'result = pos',arr.index(pos),'只')
  a,b=random.sample(range(2,11),2);n=R(30,180)
  add('count',f'从1到{n}的号码牌中，能被{a}或{b}整除的都取走。还剩几张？',f'result = sum(1 for i in range(1,{n+1}) if i % {a} and i % {b})',n-n//a-n//b+n//math.lcm(a,b),'张')
  n=R(7,30);x=R(1,n-1);legs=4*n-2*x
  add('logic',f'笼中鸡兔共{n}只，数出{legs}条腿。鸡有几只？',f'result = next(c for c in range({n+1}) if 2*c + 4*({n}-c) == {legs})',x,'只')
 print(cnt)
 assert len(l)==600
 pool=read('data_v9_strong/v9_strong_riddle_4k.jsonl');random.shuffle(pool)
 answers=set()
 for r in pool:
  f=r['meta']['family'];a=r['target']
  if f not in 'graft sound link zi hou paired_sound idiom graft_parts components swap'.split() or cnt[f]>=80 or a in answers or r['prompt'] in seen or not clean(r):continue
  r['final']=a;r['meta']['source']='v9_strong_riddle_4k'
  answers.add(a);seen.add(r['prompt']);cnt[f]+=1;l.append(r)
  if len(l)==1200:break
 print(cnt)
 assert len(l)==1200
 save('riddle_tir',l)
if sys.argv[1]=='r':riddles()


class Exact(ast.NodeTransformer):
 def visit_BinOp(self,n):
  self.generic_visit(n)
  if isinstance(n.op,ast.Div):return ast.Call(ast.Name('Fraction',ast.Load()),[n.left,n.right],[])
  return n
def maths():
 l=[];seen=set();cnt=Counter()
 def add(f,q,c,v,src='rules'):
  p='[CALC]\n'+q+'\n用 Python 标准库写可执行计算脚本，最后一行是数值表达式或 result 变量，只输出代码。'
  if p in seen:return
  v=F(v)
  if v.denominator==1:
   a=str(v)
   fmt='assert result.denominator == 1\nresult = result.numerator'
  else:
   if 10**8%v.denominator:return
   from decimal import Decimal
   a=str(Decimal(v.numerator)/Decimal(v.denominator))
   if 'E' in a or v<0:return
   fmt="scale = 10**8\nassert scale % result.denominator == 0\nz = result.numerator * scale // result.denominator\nresult = f'{z//scale}.{z%scale:08d}'.rstrip('0').rstrip('.')"
  code='from fractions import Fraction\n'+c.strip()+'\nresult = Fraction(result)\n'+fmt
  if nt(code)>350:return
  r=dict(kind='math',prefix='[CALC]',prompt=p,target=code,final=a,meta=dict(family=f,source=src))
  if not clean(r):return
  z=sb.eval_math_calc(code)
  if str(z.get('result'))!=a:return
  seen.add(p);l.append(r);cnt[f]+=1
 for i in range(80):
  n=i+9;b=2+i%5
  add('dp_steps',f'上{n}级台阶，每步走1级或{b}级，不同走法有多少种？',f'n, b = {n}, {b}\ndp = [1] + [0]*n\nfor i in range(1,n+1):\n    dp[i] = dp[i-1] + (dp[i-b] if i>=b else 0)\nresult = dp[n]',sum(math.comb(n-(b-1)*j,j) for j in range(n//b+1)))
  n=4+i//10;k=1+i%10
  if k<n:
   add('binomial_pct',f'独立抛公平硬币{n}次，至少{k}次正面朝上的概率为百分之几？只写百分号前的数。',f'from math import comb\nn, k = {n}, {k}\nresult = Fraction(100*sum(comb(n,j) for j in range(k,n+1)),2**n)',F(100*sum(sum(t)>=k for t in itertools.product([0,1],repeat=n)),2**n))
  a=3+i;b=2+i%9
  add('triangle',f'直角三角形两直角边长为{a}和{b}，连接三边中点得到的小三角形面积是多少？',f'area = Fraction({a}*{b},2)\nresult = area / 4',F(a*b,8))
  n=i+6;k=i%4+2
  add('committee_pair',f'{n}人中选{k}人组成小组并选出其中一人为组长。甲乙两人恰有一人入选，有几种方案？',f'from math import comb\nresult = 2 * comb({n}-2,{k}-1) * {k}',2*(math.comb(n-2,k-1)+(n-2)*math.comb(n-3,k-2)))
  a=i+2;b=a+i%7+1
  add('annulus',f'内外半径为{a}和{b}的圆环面积是半径为4的圆面积的多少倍？',f'# 分子分母约去圆周率\nresult = Fraction({b}**2 - {a}**2, 4**2)',F((b-a)*(b+a),16))
 print(cnt)
 pool=read('data_v9_strong/v9_strong_math_schema_2k.jsonl');random.shuffle(pool)
 for r in pool:
  f=r['meta']['family']
  if cnt[f]>=45 or not clean(r) or not re.fullmatch(r'-?\d+(\.\d{1,8})?',r['final']):continue
  c=r['target'];t=ast.parse(c)
  if any(isinstance(x,ast.Constant) and isinstance(x.value,float) or isinstance(x,ast.Name) and x.id in ('float','round') or isinstance(x,ast.Attribute) and x.attr in ('pi','sqrt') for x in ast.walk(t)):continue
  if not isinstance(t.body[-1],ast.Assign) or ast.unparse(t.body[-1].targets[0])!='result':continue
  c=ast.unparse(Exact().visit(t)).replace('from fractions import Fraction\n','')
  add(f,'\n'.join(r['prompt'].splitlines()[1:-1]),c,r['final'],'v9_strong_math_schema_2k')
  if len(l)>=1500:break
 print(len(l),cnt,sum('.' in r['final'] for r in l))
 assert len(l)>=1200
 save('math_fraction',l)
if sys.argv[1]=='m':maths()
if sys.argv[1]=='verify':
 src={r['prompt']:r['target'] for r in read('data_v9_strong/v9_strong_riddle_4k.jsonl')}
 sums=[]
 for p in sorted(out.glob('v10_*_sft.jsonl')):
  rows=read(p)
  assert check_file_leakage(p.name,rows,idx)['bank52_leakage_hits']==0
  count=Counter()
  for r in rows:
   assert clean(r) and r['bank52_leakage_hits']==0
   k=r['kind'];q=r['prompt'];t=r['target'];m=r['meta']
   if k=='arc':
    h,c=t.split('\n',1)
    pairs=[(grid(a),grid(b)) for a,b in re.findall(r'INPUT:\n([\d\n]+?)\nOUTPUT:\n([\d\n]+?)\n--',q)]
    y=m['test_output']
    assert len(pairs)==3 and h==f'[SIZE] {len(y)}x{len(y[0])}'
    z=sb.run_arc_program(c,pairs,grid(q.split('--Test Input--\n')[1].split('\n首行')[0]))
    assert z['passed']==3 and z['test_output']==y
   elif k=='math':
    assert nt(t)<=350 and str(sb.eval_math_calc(t)['result'])==r['final']
   elif t.startswith('```python\n'):
    c,a=t[10:].split('\n```\n')
    assert a==r['final'] and str(sb.eval_math_calc(c)['result'])==re.search(r'\d+',a)[0]
   else:
    assert src[q]==t==r['final']
    k='direct'
   count[k]+=1
  print(p,count,max(nt(r['target']) for r in rows),'hits=0',flush=True)
  sums.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
 assert len(sums)==3
 (out/'SHA256SUMS').write_bytes(''.join(sums).encode())

