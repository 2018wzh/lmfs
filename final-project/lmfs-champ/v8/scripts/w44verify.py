from w44lib import *
assert __debug__
checks=json.loads((V/'status/w44_checks.json').read_text(encoding='utf8'))
hashes=[];rids={};allp=set()
for path in sorted(dest.glob('*.jsonl')):
 a=list(rows(path))
 assert not check_file_leakage(path.name,a,idx)['bank52_leakage_hits']
 assert len({x['prompt'] for x in a})==len(a)
 for i,x in enumerate(a):
  p,t,k,m=x['prompt'],x['target'],x['kind'],x['meta']
  assert x['bank52_leakage_hits']==0 and safe(k,p,t)
  if 'compact' not in path.name:
   assert p not in allp
   allp.add(p)
  if k=='arc':
   gs=[[[int(c) for c in l] for l in g.splitlines()] for g in re.findall(r'(?m)^(?:[0-9]+\n){3,}',p)]
   assert len(gs)==7
   z=sb.eval_arc_program_detailed(t,list(zip(gs[:6:2],gs[1:6:2])),gs[-1])
   assert z.get('passed')==3 and z.get('test_output')==m['test_output'],(i,z)
   for g in gs+[m['test_output']]:assert safe('arc','[GRID]\n'+pp.grid_to_compact(g)+'\n','')
  elif k=='math':
   z=sb.eval_math_calc(t)
   assert length(t)<=120 and str(z.get('result'))==m['answer'],(i,z,t)
   assert p==pp.build_math_calc_prompt(p.split('\n',1)[1].rsplit('\n',1)[0])
  elif k=='code':
   z=sb.verify_code(t,checks[i])
   assert z['passed']==len(checks[i])>=5,(i,z,t)
   assert p==pp.build_code_prompt(p[7:].split('\n\n要求实现的函数签名：')[0]+'\n'+t.splitlines()[0])
  elif 'compact' in path.name:
   assert re.fullmatch('思路：.+\n答案：.+',t) and length(t)<=25 and '<' not in t
   rids[p]=t.split('\n答案：')[1]
  else:
   assert pp.build_riddle_prompt(p[9:])==p and rids.pop(p)==t and '<' not in t
 print(path.name,len(a),'ok',flush=True)
 hashes.append(sha(path.read_bytes())+'  '+path.name+'\n')
assert not rids and len(hashes)==5
b=''.join(hashes).encode();(dest/'SHA256SUMS').write_bytes(b)
print(len(allp),sha(b),sum(map(len,checks)))
