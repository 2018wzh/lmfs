import sys,json,re,hashlib,random,collections,importlib.util
from pathlib import Path
sys.path[:0]=['..','data_prep']
from train.build_v4_dataset import exclusions,hit
from audit.frozen import scan
s=importlib.util.spec_from_file_location('runtime_pp','runtime_v10/contracts/prompt_protocol.py')
pp=sys.modules[s.name]=importlib.util.module_from_spec(s);s.loader.exec_module(pp)
b=Path('../datasets/v4_raw/bank52_exclusion_hashes.json').read_bytes()
assert hashlib.sha256(b).hexdigest()=='001f64aa124ab63c575468adab94e92368c56f61ee6e36f6074cb16482b116fa'
idx=exclusions(json.loads(b))
T=Path('data_prep/releases/v8ready/train')
rng=random.Random(6101)
pattern=re.compile(r'(?m)^[0-9]+(?:\n[0-9]+)*$')
def grid(x):
 g=[[int(c) for c in l] for l in x.splitlines()]
 assert g and g[0] and len(set(map(len,g)))==1 and pp.grid_to_compact(g)==x
 return g
def make(p,t,src,f,d=0):
 gs=pattern.findall(p)
 assert len(gs)>=3 and len(gs)%2 and p.endswith(gs[-1]) and len(gs)==2*p.count('--Example ')+1
 a=grid(gs[-1]);z=grid(t)
 for x in gs+[t]:
  grid(x)
  if x.replace('\n','') in idx['arc_grids']:return
 raw=pattern.sub(lambda m:json.dumps(grid(m[0])),p[7:].replace('紧凑数字网格','JSON 二维数字矩阵'))
 assert pp.build_arc_grid_prompt(raw)==p
 r=dict(kind='arc',prefix='[GRID]',prompt=p,target=t,image='',meta=dict(source=src,family=f,d4=d,same_size=(len(a),len(a[0]))==(len(z),len(z[0]))))
 if hit(r,idx) or scan(r,T):return
 r['bank52_leakage_hits']=0
 return r
def rows(f):return map(json.loads,f.open(encoding='utf8'))
base=[]
for f in sorted((T/'fast').glob('arc-*.jsonl')):
 for x in rows(f):
  if r:=make(x['prompt'],x['target'],'v8ready',x['group_id']):base.append(r)
print('base',len(base))
head=base[0]['prompt'].split('--Example')[0]
pool=[]
for x in rows(Path('data_v10_sft/v10_arc_size_prog_sft.jsonl')):
 assert x['bank52_leakage_hits']==0
 m=x['meta'];g=m['test_output']
 assert all(type(v)==int and 0<=v<=9 for l in g for v in l)
 p=head+'--Example'+x['prompt'].split('--Example',1)[1].rsplit('\n',1)[0]
 if r:=make(p,pp.grid_to_compact(g),'program',m['family']):pool.append(r)
print('pool',len(pool))
seen={x['prompt'] for x in base}
def select(a,n,prev):
 rng.shuffle(a)
 q=collections.defaultdict(list)
 for x in a:q[x['meta']['same_size'],x['meta']['family']].append(x)
 out=[]
 while len(out)<n:
  same=sum(x['meta']['same_size'] for x in prev+out)*2<len(prev)+len(out)
  keys=[k for k in q if q[k] and k[0]==same] or [k for k in q if q[k]]
  if not keys:break
  for k in keys:
   x=q[k].pop()
   if x['prompt'] not in seen:
    out.append(x);seen.add(x['prompt']);break
 return out
aug=[]
for x in base:
 d=rng.randrange(1,8)
 def rot(t):
  g=grid(t)
  if d>=4:g=g[::-1]
  for _ in range(d%4):g=list(zip(*g[::-1]))
  return pp.grid_to_compact([list(l) for l in g])
 if r:=make(pattern.sub(lambda m:rot(m[0]),x['prompt']),rot(x['target']),'v8_d4',x['meta']['family'],d):aug.append(r)
a=base+select(aug,180,base)
a+=select(pool,1200,a)
rng.shuffle(a)
print(len(a),collections.Counter((x['meta']['source'],x['meta']['same_size']) for x in a),len({x['meta']['family'] for x in a}),max(map(lambda x:len(x['target']),a)))
assert 1600<=len(a)<=2000 and len(seen)==len(a)
out=Path('w86_work/v10_arc_direct_grid.jsonl')
out.write_bytes(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in a).encode())
assert all(not hit(x,idx) and not scan(x,T) and x['bank52_leakage_hits']==0 for x in rows(out))
print(hashlib.sha256(out.read_bytes()).hexdigest())
