from base import *
from math import comb,gcd
from fractions import Fraction
def hard():
 r=random.Random(520)
 seen=set()
 def unique(f,q,v,e,c,y):
    if q not in seen:
        seen.add(q)
        yield f,pp.build_math_calc_prompt(q),v,e,c,str(y)
 for _ in range(130):
    n=r.randint(12,33);k=r.randint(3,8);m=r.randint(3,8)
    if k<n<k*m:
        d=[1]+[0]*n
        for i in range(k):d=[sum(d[max(0,j-m):j]) for j in range(n+1)]
        yield from unique('bounded',f'把{n}颗相同棋子分给{k}位不同棋手，每人至少一颗且至多{m}颗，分法有几种？',f'n={n}, k={k}, m={m}','每人预留一颗，再对超上限的人容斥',f'from math import comb\nn,k,m={n},{k},{m}\nresult=sum((-1)**j*comb(k,j)*comb(n-1-j*m,k-1) for j in range(k+1) if n-j*m>=k)',d[n])
    a=r.randint(8,33);b=r.randint(6,30);h=r.randint(1,a-1)
    count=sum(1 for x in range(1,a) for y in range(1,b) if h*y<b*x<a*b-(a-h)*y)
    yield from unique('pick',f'三角形顶点为(0,0)、({a},0)、({h},{b})，严格内部有多少整点？',f'底={a}, 高={b}, 顶点横坐标={h}','Pick 定理：2I=底×高−边界格点数+2',f'from math import gcd\na,b,h={a},{b},{h}\nresult=(a*b-a-gcd(h,b)-gcd(a-h,b)+2)//2',count)
    a,b,c=r.sample(range(3,17),3);s=r.randint(5,9)
    p=Fraction(sum(comb(a,i)*comb(b,j)*comb(c,s-i-j) for i in range(1,s) for j in range(1,s-i)),comb(a+b+c,s))
    yield from unique('urn3',f'袋中红、蓝、黄球各{a}、{b}、{c}枚，等概率不放回抽{s}枚，三色齐全的概率是多少？用最简分数。',f'三色数量={a},{b},{c}，抽取数={s}','容斥扣掉缺一种色的组合，补回单色组合',f'from math import comb\nfrom fractions import Fraction\nv=[{a},{b},{c}]\nn=sum(v)\nk={s}\nt=comb(n,k)\nresult=Fraction(t-sum(comb(n-i,k)-comb(i,k) for i in v),t)',p)
    n=r.randint(30,160);m=r.randint(3,18)
    y=sum(gcd(i,j)==m for i in range(1,n) for j in range(i+1,n+1))
    yield from unique('totient',f'求满足 1≤x<y≤{n} 且 gcd(x,y)={m} 的整数对数。',f'N={n}, g={m}','约去公因子，对较大数累加欧拉函数',f'n={n}//{m}\np=list(range(n+1))\nfor i in range(2,n+1):\n if p[i]==i:\n  for j in range(i,n+1,i):p[j]-=p[j]//i\nresult=sum(p[2:])',y)
    n=r.randint(7,18);k=r.randint(3,7)
    y=sum((-1)**i*comb(k,i)*(k-i)**n for i in range(k+1))
    yield from unique('onto',f'{n}封不同的信投到{k}个有编号的信箱，每箱非空，共多少种投法？',f'信数={n}, 箱数={k}','新信投入已占用箱或独占一个箱，递推满射数',f'k={k}\nd=[1]+[0]*k\nfor _ in range({n}):d=[0]+[j*(d[j]+d[j-1]) for j in range(1,k+1)]\nresult=d[k]',y)
    n=r.randint(8,26);m=r.randint(2,min(7,n//3))
    d={(0,0):1}
    for i in range(n):
        t=defaultdict(int)
        for (j,g),v in d.items():
            t[j,max(0,g-1)]+=v
            if not g:t[j+1,2]+=v
        d=t
    yield from unique('spacing',f'一排{n}个座位选{m}个，每两个选中的座位之间至少隔两个未选座位，有几种选法？',f'座位数={n}, 选取数={m}','去掉每个必需间隔的两个空位后选位置',f'from math import comb\nresult=comb({n}-2*({m}-1),{m})',sum(v for (j,g),v in d.items() if j==m))
    n=r.randint(7,24);m=r.randint(2,8)
    y=sum(gcd(i,n)==1 for i in range(1,n+1))
    ref=sum(m**gcd(i,n) for i in range(n))//n
    yield from unique('necklace',f'{n}颗珠子串成圆环，每颗可取{m}色之一。旋转相同视为一种，翻转不合并，有多少种？',f'珠数={n}, 色数={m}','按循环节长度分组求旋转不动点的平均数',f'from math import gcd\nn={n}\nresult=sum({m}**(n//d)*sum(gcd(i,d)==1 for i in range(1,d+1)) for d in range(1,n+1) if n%d==0)//n',ref)
    n=r.randint(15,110);k=r.randint(3,n-3);p=r.choice([2,3,5,7])
    a=comb(n,k);v=0
    while a%p==0:a//=p;v+=1
    if v:
        yield from unique('legendre',f'组合数 C({n},{k}) 能被 {p} 的几次方整除？求最大非负整数指数。',f'n={n}, k={k}, p={p}','阶乘中素数指数相减',f'def v(n):\n s=0\n while n:\n  n//={p}\n  s+=n\n return s\nresult=v({n})-v({k})-v({n-k})',v)
    n=r.randint(5,16);s=r.randint(6,2*n)
    y=Fraction(sum(i+j+k==s for i in range(1,n+1) for j in range(1,n+1) for k in range(1,n+1)),n**3)
    yield from unique('dice3',f'独立抛三枚均匀的{n}面骰，点数从1到{n}，总和为{s}的概率是多少？用最简分数。',f'面数={n}, 总和={s}','正整数解按越界骰子数容斥，再除以样本总数',f'from fractions import Fraction\nfrom math import comb\nn,s={n},{s}\nresult=Fraction(sum((-1)**i*comb(3,i)*comb(s-i*n-1,2) for i in range(4) if s-i*n>=3),n**3)',y)
    a,b=r.sample(range(3,19),2)
    y=sum((a-i+1)*(b-i+1) for i in range(1,min(a,b)+1))
    yield from unique('squares',f'{a}行{b}列单位方格组成的长方形，沿网格线能找到多少个正方形（包括所有尺寸）？',f'行={a}, 列={b}','展开各边长的放置数，使用平方和公式',f'a,b=sorted([{a},{b}])\nresult=a*(a+1)*(2*a+1)//6+(b-a)*a*(a+1)//2',y)

