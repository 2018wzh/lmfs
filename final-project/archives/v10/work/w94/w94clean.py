import ast as A,json,re,pathlib,shutil
P=pathlib.Path
root=P(__file__).parent/'pre_clean_w88_backup'
env=json.loads((root/'runtime_v10/candidate.json').read_text())['settings']
for f in (root/'deploy_37563').glob('*.sh'):
 t=P('deploy_37563')/f.name
 if not f.name.startswith('start_v10'):
  t.unlink(missing_ok=True);continue
 s=f.read_text()
 env.update(re.findall(r'(V\d+_\w+)=([01])\b',s))
 s=re.sub('^export V[0-9].*\n','',s,flags=re.M).replace('lo\nexport CUDA_VISIBLE_DEVICES=0\n','lo\n')
 t.write_text(s,newline='\n')
C=A.Constant
def key(n):return A.unparse(n)
class Fold(A.NodeTransformer):
 def visit_FunctionDef(self,n):
  if n.name in 'enabled deep_debug deep_review cast_pair riddle _search_with_feedback_repair _score_near_miss _build_train_feedback _serial_views'.split():return None
  if n.name=='deepen':n.body=A.parse("return kind == 'arc'").body
  if n.name=='routes':n.body=A.parse("return {'picture':'pic3','riddle':'pic3','cast':'cast-v8'}").body
  if n.name=='lora_args':return None
  if n.name=='request_scope' and file=='backend':n.body=[A.Expr(A.Yield(None))]
  return self.generic_visit(n)
 visit_AsyncFunctionDef=visit_FunctionDef
 def visit_Name(self,n):
  if isinstance(n.ctx,A.Load) and n.id in vals:return C(vals[n.id])
  return n
 def visit_Attribute(self,n):
  if key(n)=='self._gate' and file=='backend' and isinstance(n.ctx,A.Load):return C(None)
  return self.generic_visit(n)
 def visit_Call(self,n):
  f=key(n.func)
  if f in ['flexible.enabled','enabled','native_gate.active'] or f=='active' and file=='native_gate':return C(True)
  if f=='any' and 'V80_' in key(n):return C(False)
  if n.args and isinstance(n.args[0],C):
   k=n.args[0].value
   if f=='on':return C(k not in ('MATH_V2','ARENA_P0','OBJECT_COMP','OBJECT_ADAPTIVE','ARC_DSL_V2'))
   if f in ['v9.enabled','v9.trial','v10.enabled']:return C(env.get(('V10_' if f.startswith('v10') else 'V9_')+k)=='1')
   if f=='v10.deepen':return C(k=='arc')
   if f=='os.getenv' and re.match(r'V\d',k):return C(env.get(k))
  return self.generic_visit(n)
 def visit_Compare(self,n):
  self.generic_visit(n)
  if isinstance(n.left,C) and all(isinstance(i,(C,A.Tuple)) for i in n.comparators) and not any(isinstance(i,(A.Name,A.Call)) for i in A.walk(n)):return C(eval(key(n)))
  return n
 def visit_UnaryOp(self,n):
  self.generic_visit(n)
  return C(not n.operand.value) if isinstance(n.op,A.Not) and isinstance(n.operand,C) else n
 def visit_BoolOp(self,n):
  self.generic_visit(n)
  v=[]
  for i,x in enumerate(n.values):
   if isinstance(x,C):
    if bool(x.value)==isinstance(n.op,A.Or):v.append(x);break
    if i+1<len(n.values):continue
   v.append(x)
  n.values=v
  if len(v)==1:return v[0]
  return n
 def visit_If(self,n):
  self.generic_visit(n)
  if isinstance(n.test,C):return n.body if n.test.value else n.orelse
  if isinstance(n,A.If) and not n.body:n.body=[A.Pass()]
  return n
 visit_IfExp=visit_If
 def visit_Assign(self,n):
  if key(n.targets[0])=='self._gate' or key(n.targets[0])=='gate' and file=='backend':return None
  return self.generic_visit(n)
 def visit_ClassDef(self,n):
  if n.name in ('_Ticket','_SharedGate'):return None
  return self.generic_visit(n)
for f in (root/'runtime_v10').rglob('*'):
 if not f.is_file() or any('cache' in p for p in f.parts):continue
 t=P(f.relative_to(root));file=f.stem
 if file in 'candidate launch start evaluate_v6 sprint_eval eval_dev launch_vllm shared_profile v8 v9 numeric_vote tie_review build_split_manifest'.split():
  t.unlink(missing_ok=True);continue
 if f.suffix!='.py' or file.startswith('test'):continue
 s=f.read_text('utf-8-sig')
 if file=='connect_agent':s=s[:s.index('    root = Path')]+s[s.index('    # Backend'):]
 if file=='pk_server':s=s.replace('if os.getenv("V6_POEM_TOKENIZER"):','if model:').replace('os.environ["V6_POEM_TOKENIZER"]','model')
 s=s.replace('"team-model"','os.path.abspath("../base_mb")')
 s=re.sub(r'arc_cpu_solver(: bool )?= ?False,','',s).replace('f"arc_cpu_solver={False} "','')
 s=re.sub(r'^\s*(?:enable_feedback_repair:|self.enable_feedback_repair =|arc_feedback_repair:|enable_feedback_repair=|deep_ms[:=]|deep_session=).*$', '',s,flags=re.M)
 s=s.replace('self.enable_feedback_repair','False').replace('cand.meta.get("v10_top2")','False')
 if file=='v10':s=re.sub('^PICTURE = .*','',s,flags=re.M).replace('Opt-in student','Production student')
 if file=='solvers':
  s=s.replace('deep = v10.active(session) and v10.deepen("arc")','arc_turn = v10.active(session)').replace('if deep:\n                    reserve','if arc_turn:\n                    reserve').replace('if deep\n','if arc_turn\n',1)
  s=s.replace('any(os.getenv(k)=="1"for k in ("V80_ORDER","V80_RECALC","V80_BOTH"))','False')
 vals={'solvers':dict(deep=False,inferred=False,multi=False,top2=False,challenge=False,compact=False,extract=False,diverse=True),
 'arc_search':dict(stagger=False,repair=False,batch=True),'math_fusion':dict(deep_ms=0,structured=False),'code_codet':dict(deep_session=None,alternative=True,diverse=True),'flexible':dict(fixed=False,original=False),'backend':dict(gate=None),'native_gate':dict(long=True,policy='pick',deadlock=False)}.get(file,{})
 tree=A.parse(s)
 old=A.dump(tree)
 tree=Fold().visit(tree)
 if old!=A.dump(tree) or file in ('connect_agent','pk_server'):
  s=A.unparse(tree)+'\n'
 t.write_text(s,encoding='utf8',newline='\n')
