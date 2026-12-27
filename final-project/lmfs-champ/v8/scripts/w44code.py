from w44lib import *
from itertools import combinations,product
import copy
A=[];checks=[]
def emit(f,desc,sig,body,cases,ref):
 t=f'def solve({sig}):\n '+body.replace('\n','\n ')
 p=pp.build_code_prompt('使用 Python 3，不修改输入。'+desc+'\n'+t.splitlines()[0])
 fn=run(t)['solve'];ts=[]
 for x in cases:
  v=ref(*x);y=fn(*copy.deepcopy(x))
  assert y==v and type(y)==type(v),(p,t,x,v,y)
  ts.append(f'assert solve(*{x!r}) == {v!r}')
 assert len(set(ts))>=5
 run(t+'\n'+'\n'.join(ts))
 if safe('code',p,t):
  A.append(row('code',f,p,t,assertions=len(ts)));checks.append(ts)
nums=[([] ,),([0],),([-2],),([1,1],),([0,0,0],),([4,-1,2,2,-3,0],),([-4,-2,-3],),([9,-7,8,2,8,3,0],),([3,2,1,0,1,2,3],),([1,2,3,4,5,6,7],),([10**9,-10**9,0],)]
rel=[('严格升','x<y'),('不降','x<=y'),('相邻项奇偶不同','(x-y)%2!=0'),('相邻项异号且非零','x*y<0'),('相邻项差的绝对值至少2','abs(x-y)>=2'),('相邻项不等','x!=y'),('相邻项和被3整除','(x+y)%3==0')]
metrics=[('方案数','1','sum',1),('最大长度','1','max',1),('最大元素和','y','max',0),('最小元素和','y','min',0)]
for (cn,e),(label,init,op,inc),gap in product(rel,metrics,[1,2]):
 def ref(a):
  sols=[s for l in range(1,len(a)+1) for s in combinations(range(len(a)),l) if all(j-i>=gap and eval(e,dict(x=a[i],y=a[j])) for i,j in zip(s,s[1:]))]
  if op=='sum':return len(sols)
  return (max if op=='max' else min)((len(s) if inc else sum(a[i] for i in s) for s in sols),default=0)
 expr='1+sum(v)' if op=='sum' else f'{init}+{op}([0]+v)'
 emit('subsequence',f'整数列表a，长至多800。选非空子序列，要求{cn}，相邻入选下标差至少{gap}。按下标区分，返回{label}，无解返回0。','a',f'd=[]\nfor j,y in enumerate(a):\n v=[d[i] for i,x in enumerate(a[:max(0,j-{gap-1})]) if {e}]\n d.append({expr})\nreturn {op}(d) if d else 0',nums,ref)
strings=[(s,) for s in ('','a','00','ab','aba','aaa','abab','aabbac','ab12ba','AaaA','122333','0000','xyzzyx','aaabbba')]
for (cn,e),cap,op in product([('回文','w==w[::-1]'),('字符互异','len(set(w))==len(w)'),('首尾相同','w[0]==w[-1]'),('各字符出现次数相等','len({w.count(c) for c in w})==1'),('至多一种字符出现奇数次','sum(w.count(c)%2 for c in set(w))<=1'),('字符非降序','list(w)==sorted(w)'),('相邻字符均不同','all(x!=y for x,y in zip(w,w[1:]))')],[2,3,5],['sum','min','even']):
 def ref(s):
  vals=[]
  for mask in range(1<<max(len(s)-1,0)):
   p=[0]+[i for i in range(1,len(s)) if mask>>(i-1)&1]+([len(s)] if s else [])
   if all(j-i<=cap and eval(e,dict(w=s[i:j])) for i,j in zip(p,p[1:])):vals.append(len(p)-1)
  return len(vals) if op=='sum' else min(vals) if op=='min' else sum(v%2==0 for v in vals)
 label={'sum':'切法数','min':'最少段数','even':'段数为偶数的切法数'}[op]
 start,zero,step,end={'sum':('1','0','d[j]+=d[i]','d[-1]'),'min':('0','j','d[j]=min(d[j],1+d[i])','d[-1]'),'even':('[1,0]','[0,0]','d[j][0]+=d[i][1];d[j][1]+=d[i][0]','d[-1][0]')}[op]
 emit('partition',f'将长度不超过5000的ASCII串s切成连续非空段，每段长至多{cap}且满足条件「{cn}」。不同切点集合算不同方案。空串只有零段一种切法。返回{label}。','s',f'd=[{start}]\nfor j in range(1,len(s)+1):\n d.append({zero})\n for i in range(max(0,j-{cap}),j):\n  w=s[i:j]\n  if {e}:{step}\nreturn {end}',strings,ref)
graphs=[(1,[]),(2,[]),(2,[(1,0,0)]),(3,[(0,1,1),(1,2,2),(0,2,5)]),(4,[(0,1,2),(1,1,1),(1,3,3),(0,3,9)]),(3,[(0,1,1),(0,1,1),(1,2,0),(2,0,3)]),(1,[(0,0,1),(0,0,2)]),(4,[(0,1,0),(1,2,1),(2,3,0)]),(2,[(0,1,3),(1,0,1),(0,0,0)])]
for (cn,e),h,at,op in product([('全部','True'),('偶权','w%2==0'),('正权','w>0'),('非自环','u!=v')],[2,3,4],['恰好','至多'],['sum','min','max']):
 def ref(n,edges):
  def walk(i,k,c):
   if i==n-1 and (at=='至多' or k==0):yield c
   if k:
    for u,v,w in edges:
     if u==i and eval(e):yield from walk(v,k-1,c+w)
  vs=list(walk(0,h,0))
  return len(vs) if op=='sum' else (min if op=='min' else max)(vs,default=-1)
 start='1' if op=='sum' else '0'
 update='b[v]=b.get(v,0)+d[u]' if op=='sum' else f'b[v]={op}(b.get(v,d[u]+w),d[u]+w)'
 label={'sum':'游走数','min':'最小总权','max':'最大总权'}[op]
 emit('walk',f'有向图点编号0至n-1，n正。edges是至多十万条非负整数权边(u,v,w)的列表。只允许使用{cn}边，从0走{at}{h}步到n-1，可重复经过终点和边。平行边按下标区分。返回{label}，无路返回{0 if op=="sum" else -1}。','n, edges',f'd={{0:{start}}}\na=[]\nfor i in range({h+1}):\n if {"True" if at=="至多" else "i=="+str(h)} and n-1 in d:a.append(d[n-1])\n b={{}}\n for u,v,w in edges:\n  if u in d and {e}:{update}\n d=b\nreturn {op}(a) if a else {0 if op=="sum" else -1}',graphs,ref)
for (cn,e),m,r,op in product(rel,[2,3,5],[0,1],['sum','max']):
 def ref(a):
  vs=[j-i for j in range(1,len(a)+1) for i in range(j) if sum(a[i:j])%m==r and all(eval(e,dict(x=a[k-1],y=a[k])) for k in range(i+1,j))]
  return len(vs) if op=='sum' else max(vs,default=0)
 step='v+=d.get(t,0)\n d[s]=d.get(s,0)+1' if op=='sum' else 'v=max(v,i-d.get(t,i))\n d.setdefault(s,i)'
 emit('window',f'整数列表a长至多20万。找满足「{cn}」且和模{m}为{r}的非空连续子数组。按位置区分，返回{"总个数" if op=="sum" else "最大长度"}，无解返回0。要求线性时间。','a',f's=v=0\nfor i,y in enumerate(a):\n if i:x=a[i-1]\n if not i or not ({e}):d={{s:{"1" if op=="sum" else "i-1"}}}\n s=(s+y)%{m}\n t=(s-{r})%{m}\n {step}\nreturn v',nums,ref)
for (cn,e),op in product(rel,['min','sum','max']):
 def ref(a):
  vals=[sum(abs(x-y) for x,y in zip(t,t[1:])) for p in product([0,1],repeat=len(a)) for t in [[-x if b else x for x,b in zip(a,p)]] if all(eval(e,dict(x=x,y=y)) for x,y in zip(t,t[1:]))]
  return len(vals) if op=='sum' else (min if op=='min' else max)(vals,default=-1)
 label={'sum':'方案数','min':'相邻差绝对值之和的最小值','max':'相邻差绝对值之和的最大值'}[op]
 update='b[y]=b.get(y,0)+v' if op=='sum' else f'c=v+(0 if x is None else abs(x-y))\n    b[y]={op}(b.get(y,c),c)'
 emit('signed',f'整数列表a长至多10000，每项独立乘以+1或-1，零的两种选择也区分。要求新数组{cn}。返回{label}。空列表有一种方案，代价为0。无解返回{0 if op=="sum" else -1}。','a',f'd={{None:{int(op=="sum")}}}\nfor z in a:\n b={{}}\n for y in (z,-z):\n  for x,v in d.items():\n   if x is None or {e}:\n    {update}\n d=b\nreturn {op}(d.values()) if d else {0 if op=="sum" else -1}',nums,ref)
for sep,quote,op in product([',','|',';'],['"',"'"],['fields','long','empty','sizes']):
 cases=[(s,) for s in ['',sep,quote*2,sep*3,'a'+sep+'b',quote+sep+quote,'ab'+quote+'a'+sep+quote,quote*4,quote+'a'+quote*2+'b'+quote,quote,sep+'a'+sep,quote*3]]
 def ref(s):
  import re
  a=[''];i=0
  while i<len(s):
   if s[i]==sep:a.append('');i+=1
   elif s[i]==quote:
    m=re.match(quote+'(?:'+quote*2+'|[^'+quote+'])*'+quote,s[i:])
    if not m:return None
    a[-1]+=m[0][1:-1].replace(quote*2,quote);i+=len(m[0])
   else:a[-1]+=s[i];i+=1
  return eval(end)
 label,end={'fields':('字段列表','a'),'long':('首个最长字段','max(a,key=len)'),'empty':('空字段个数','a.count("")'),'sizes':('各字段长度列表','list(map(len,a))')}[op]
 emit('parse',f'解析字符串s。引号字符为「{quote}」，在字段任意位置可开启引用。引用内连续两个引号表示一个字面引号，单个引号关闭引用。只在引用外按「{sep}」分隔，保留空字段，空串算一个空字段。未闭合返回None，否则去除引用标记并解码后返回{label}。','s',f'a=[""]\ni=0\nq=False\nwhile i<len(s):\n c=s[i];i+=1\n if c=={quote!r}:\n  if q and i<len(s) and s[i]==c:a[-1]+=c;i+=1\n  else:q=not q\n elif not q and c=={sep!r}:a.append("")\n else:a[-1]+=c\nreturn None if q else {end}',cases,ref)

save44('code',A)
(V/'status/w44_checks.json').write_text(dump(checks),encoding='utf8')
print(sum(map(len,checks)))

