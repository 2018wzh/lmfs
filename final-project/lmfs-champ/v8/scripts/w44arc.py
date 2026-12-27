from w44lib import *
import numpy as np
rng=np.random.default_rng(440)
ops=[
('左盖右','x or y',lambda a,b:np.where(a,a,b)),
('右盖左','y or x',lambda a,b:np.where(b,b,a)),
('仅左独有','x if not y else 0',lambda a,b:a*(b==0)),
('仅右独有','y if not x else 0',lambda a,b:b*(a==0)),
('重叠取左','x if y else 0',lambda a,b:a*(b!=0)),
('留单层','0 if x and y else x+y',lambda a,b:(a+b)*((a*b)==0)),
('重叠涂8','8 if x and y else x+y',lambda a,b:np.where(a*b,8,a+b)),
('补共同空洞','0 if x or y else 8',lambda a,b:8*((a+b)==0)),
('重叠取右','y if x else 0',lambda a,b:b*(a!=0))]
syms=['原位','左右翻','上下翻','转半圈','转置','顺转90','逆转90','副对角翻']
post=[
('向右沉降','return [sorted(r,key=bool) for r in g]'),
('向下沉降','return [list(r) for r in zip(*(sorted(c,key=bool) for c in zip(*g)))]'),
('右接镜像','return [r+r[::-1] for r in g]'),
('圈出四邻空格','return [[v or 7*any(g[a][b] for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)) if 0<=a<n and 0<=b<n) for j,v in enumerate(r)] for i,r in enumerate(g)]'),
('横向同排首尾间补6','for r in g:\n  p=[i for i,v in enumerate(r) if v]\n  if p:\n   for i in range(min(p),max(p)):r[i]=r[i] or 6\n return g'),
('保留四连块中最大者含并列','s={(i,j) for i,r in enumerate(g) for j,v in enumerate(r) if v}\n blocks=[]\n while s:\n  t=[s.pop()]\n  for i,j in t:\n   for p in ((i+1,j),(i-1,j),(i,j+1),(i,j-1)):\n    if p in s:s.remove(p);t.append(p)\n  blocks.append(t)\n for t in blocks:\n  if len(t)<max(map(len,blocks)):\n   for i,j in t:g[i][j]=0\n return g'),
('按行非零数升序稳定排列','return sorted(g,key=lambda r:n-r.count(0))'),
('非零格改为自身加四邻的非零格数','return [[sum(bool(g[a][b]) for a,b in ((i,j),(i-1,j),(i+1,j),(i,j-1),(i,j+1)) if 0<=a<n and 0<=b<n) if v else 0 for j,v in enumerate(r)] for i,r in enumerate(g)]')]
def oracle(g,l):
 n=len(g);o=g.copy()
 if l==1:return oracle(g.T,0).T
 if l==0:
  for r in o:r[:]=np.pad(r[r!=0],(sum(r==0),0))
 if l==2:return np.hstack((g,np.fliplr(g)))
 if l in (3,7):
  a=np.pad((g!=0).astype(int),1)
  c=a[1:-1,1:-1]+a[:-2,1:-1]+a[2:,1:-1]+a[1:-1,:-2]+a[1:-1,2:]
  return np.where(g,g,7*(c>0)) if l==3 else c*(g!=0)
 if l==4:
  for r in o:
   p=np.flatnonzero(r)
   if len(p):r[p[0]:p[-1]]=np.where(r[p[0]:p[-1]],r[p[0]:p[-1]],6)
 if l==5:
  sets=[]
  for p in map(tuple,np.argwhere(g)):
   near=[s for s in sets if any(abs(x-p[0])+abs(y-p[1])==1 for x,y in s)]
   sets=[s for s in sets if s not in near]+[{p}.union(*near)]
  for s in sets:
   if len(s)<max(map(len,sets)):
    for p in s:o[p]=0
 if l==6:return g[np.argsort(np.count_nonzero(g,axis=1),kind='stable')]
 return o
A=[];seen=set()
for (name,expr,op),k,(l,(title,tail)) in itertools.product(ops,range(8),enumerate(post)):
 i,j=('j','i') if k&4 else ('i','j')
 if k&(1 if k&4 else 2):i='n-1-'+i
 if k&(2 if k&4 else 1):j='n-1-'+j
 t=f'def transform(grid):\n # 9分隔，右板{syms[k]}，{name}，{title}\n n=len(grid)\n g=[]\n for i in range(n):\n  r=[]\n  for j in range(n):\n   x,y=grid[i][j],grid[{i}][n+1+({j})]\n   r.append({expr})\n  g.append(r)\n '+tail
 fn=run(t)['transform'];q='根据示例推断相同的网格变换。\n'
 for h,n in enumerate([5,6,7,6]):
  for attempt in range(500):
   a,b=rng.integers(1,6,(2,n,n))*(rng.random((2,n,n))<(.36+.08*h))
   c=b.T if k&4 else b
   if k&2:c=c[::-1]
   if k&1:c=c[:,::-1]
   g=op(a,c);o=oracle(g,l)
   if np.count_nonzero(o)>=2 and not np.array_equal(o,g):break
  else:raise ValueError((name,k,l))
  x=np.column_stack((a,[9]*n,b)).tolist();y=o.tolist()
  assert dump(x) not in seen;seen.add(dump(x))
  assert fn(x)==y
  q+=f'--Example {h}--\nINPUT:\n{dump(x)}\nOUTPUT:\n{dump(y)}\n' if h<3 else '--Test Input--\n'+dump(x)
 p=pp.build_arc_program_prompt(q)
 if safe('arc',p,t) and safe('arc','[GRID]\n'+pp.grid_to_compact(y)+'\n',''):A.append(row('arc',name+'_'+title,p,t,test_output=y,verified_pairs=4))
save44('arc',A)
