from w44lib import *
from itertools import combinations as C,product
from math import comb,gcd
a={}
def add(k,q,h,t,v,src='original'):
 p=pp.build_math_calc_prompt(q)
 t='# '+h+'\n'+t
 if length(t)>120 or not safe('math',p,t):return
 y=run(t)['result']
 assert F(y)==F(str(v)),(q,t,y,v)
 a[p]=row('math',k,p,t,answer=str(y),source=src)
gold={x['id']:x['final'] for x in refs('math')}
for x in batch('calculation'):
 k=x['group_id'][5:];t=x['target'];q=x['prompt'].splitlines()[1]
 if k not in 'corner_flags detours rooks knight_draw square_traps dominoes square_tiles elbows shaded_edges cheapest'.split():continue
 g=re.findall("'([0-9]{2,})'",t)
 if not g:continue
 b="g='"+' '.join(g)+"'.split()\n"
 s=b+"s={(i,j) for i,r in enumerate(g) for j,c in enumerate(r) if c=='1'}\n"
 z='from itertools import combinations as C\n'
 h,u={
 'corner_flags':('固定两行，从公共蓝列选两列',z+b+"from math import comb\nresult=sum(comb(sum(x==y=='1' for x,y in zip(r,l)),2) for r,l in C(g,2))"),
 'detours':('障碍清零，累加上方和左方',b+"d=[1]+[0]*len(g[0])\nfor r in g:\n for i,c in enumerate(r):d[i]=int(c)*(d[i]+d[i-1])\nresult=d[-2]"),
 'rooks':('选格后检验行列均互异',z+s+f"result=sum(all(len(set(r))==len(p) for r in zip(*p)) for p in C(s,{re.search('[0-9]+',q)[0] if k=='rooks' else 0}))"),
 'knight_draw':('等可能点对，平方距离为5',z+s+'from fractions import Fraction\nresult=Fraction(sum((i-x)**2+(j-y)**2==5 for (i,j),(x,y) in C(s,2)),len(s)*(len(s)-1)//2)'),
 'square_traps':('有向边左转，每方形四次',s+t.splitlines()[-1]),
 'dominoes':('枚举不交边对',z+s+"e=[{p,q} for p,q in C(s,2) if sum(abs(i-j) for i,j in zip(p,q))==1]\nresult=sum(not x&y for x,y in C(e,2))"),
 'square_tiles':('逐行验连续蓝段',b+"result=sum(all(r[j:j+k]=='1'*k for r in g[i:i+k]) for k in range(2,len(g)+1) for i in range(len(g)-k+1) for j in range(len(g[0])))"),
 'elbows':('每个小方块选四格中的三蓝格',z+b+"from math import comb\nresult=sum(comb((r[i:i+2]+l[i:i+2]).count('1'),3) for r,l in zip(g,g[1:]) for i in range(len(r)-1))"),
 'shaded_edges':('四边总数扣除重复接缝',s+f"result={re.search('[0-9]+',q)[0] if k=='shaded_edges' else 0}*(4*len(s)-sum(((i+1,j) in s)+((i,j+1) in s) for i,j in s))"),
 'cheapest':('费用加上较小前驱',b+"d=[0]+[999]*len(g[0])\nfor r in g:\n for i,c in enumerate(r):d[i]=int(c)+min(d[i],d[i-1])\nresult=d[-2]")}[k]
 add(k,q+'\n'+('1=blue, 0=white\n' if k!='cheapest' else '')+'\n'.join(g),h,u,gold[x['id']],'v8ready/train/calculation')
print(Counter(x['meta']['family'] for x in a.values()),flush=True)
for j in range(30):
 n=11+j;m=3+j%5;r=j%3
 def put(k,q,h,t,v):add(k,q,h,t,v)
 z='from math import comb as C\n'
 put('cycle',f'{n}盏路灯围成圈，位置有编号。恰亮{m}盏且相邻不能同时亮，有几种亮法？','按首灯亮灭拆成路径',z+f'result=C({n-m},{m})+C({n-m-1},{m-1})',sum(min([b-a for a,b in zip(c,c[1:])]+[c[0]+n-c[-1]])>1 for c in C(range(n),m)) if n<=19 else (comb(n-m,m)*n//(n-m) if n>=2*m else 0))
 put('lattice',f'How many lattice points lie strictly inside the triangle (0,0),({n},0),(0,{m+2})?','Pick: 2I=2A-B+2',f'from math import gcd\nresult=({n}*{m+2}-{n}-{m+2}-gcd({n},{m+2})+2)//2',sum(x*(m+2)+y*n<n*(m+2) for x in range(1,n) for y in range(1,m+2)))
 put('subset',f'从1到{n}不放回等概率取三数，和除以{m}余{r}的概率是多少？用最简分数。','按无序三元组计数',z+f'from fractions import Fraction\nfrom itertools import combinations\na=list(combinations(range(1,{n+1}),3))\nresult=Fraction(sum(sum(t)%{m}=={r} for t in a),len(a))',F(sum((i+l+b)%m==r for i in range(1,n+1) for l in range(1,i) for b in range(1,l)),comb(n,3)))
 d=5+j%7;w=n*m+1
 put('shifts',f'A makes {m} parts/day and B makes {d}. A works on odd days, B on even days. Both rest on multiples of 7. On which day is part {w} completed? Start at day 1.','休息日不改变奇偶',f's=0\ni=0\nwhile s<{w}:\n i+=1\n if i%7:s+={m} if i%2 else {d}\nresult=i',next(i for i in range(1,500) if (i+1)//2*m+i//2*d-(i//7+1)//2*m-i//14*d>=w))
 N=1000+j*137
 put('digits',f'1至{N}中，十进制表示恰含一个0且能被{m}整除的整数有几个？','仅枚举正倍数，避免前导零',f"result=sum(str(i).count('0')==1 for i in range({m},{N+1},{m}))",sum(i%m==0 and len(str(i).replace('0',''))==len(str(i))-1 for i in range(1,N+1)))
 l=[1,3]
 for _ in range(N):l.append((m*l[-1]-l[-2])%n)
 put('period',f'a(0)=1, a(1)=3, a(k+2)={m}a(k+1)-a(k). Find the least nonnegative residue of a({N}) modulo {n}.','相邻两项同步推进',f'a,b=1,3\nfor _ in range({N}):a,b=b,({m}*b-a)%{n}\nresult=a',l[N])
 put('coprime',f'分母为{n*6}的最简正分数中，严格介于1/{m}与1/2之间的有几个？','交叉相乘排除端点',f'from math import gcd\nresult=sum(gcd(x,{6*n})==1 for x in range({6*n}//{m}+1,{3*n}))',sum(F(x,6*n).denominator==6*n and F(1,m)<F(x,6*n)<F(1,2) for x in range(6*n)))
 b=n//2+1
 put('caps',f'Distribute {n} identical counters into four labeled boxes, none empty, each with at most {b} counters. How many allocations?','先各放一枚，再容斥超限箱',z+f'result=sum((-1)**i*C(4,i)*C({n-1}-i*{b},3) for i in range(5) if i*{b}<={n-4})',sum(1<=n-sum(t)<=b for t in product(range(1,b+1),repeat=3)))
 put('ballot',f'从原点到({n},{m})每步向右或向上一个单位，全程不越过直线y=x（允许相切），有多少条路径？','反射首次越界的前缀',z+f'result=C({n+m},{m})-C({n+m},{m-1})',comb(n+m,m)*(n-m+1)//(n+1))
 put('valuation',f'How many trailing zeros does {N}! have in base {2**m*3}?','取两种素因子可供的完整组数',f'def v(p):\n n,s={N},0\n while n:\n  n//=p\n  s+=n\n return s\nresult=min(v(2)//{m},v(3))',min(sum(N//2**i for i in range(1,14))//m,sum(N//3**i for i in range(1,10))))
 put('chords',f'圆周上有{n}个点，任三条弦不在圆内共点。画出全部弦，圆盘内部被分成多少块？','每条弦增一区，每个内交点再增一区',z+f'result=1+C({n},2)+C({n},4)',1+sum(i+comb(i,3) for i in range(n)))
 put('dice',f'Roll two fair {n}-sided dice numbered 1 to {n}. Given distinct results, find the exact probability their difference in absolute value is at least {m}.','按差值累加无序对',f'from fractions import Fraction\nresult=Fraction(({n}-{m}+1)*({n}-{m}),{n}*{n-1})',F(sum(abs(i-k)>=m for i,k in C(range(n),2)),comb(n,2)))
save44('math',list(a.values()))
