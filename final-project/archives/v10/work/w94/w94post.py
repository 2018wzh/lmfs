from pathlib import Path as P
import ast as A,re
root=P(__file__).parent/'pre_clean_w88_backup/runtime_v10'
def cut(a,b,sub=''):
 global s
 i=s.index(a);s=s[:i]+sub+s[s.index(b,i):]
class Trim(A.NodeTransformer):
 def generic_visit(self,n):
  n=super().generic_visit(n)
  for name in ('body','orelse','finalbody'):
   b=getattr(n,name,None)
   if isinstance(b,list):
    for i,z in enumerate(b):
     if isinstance(z,(A.Return,A.Continue,A.Break,A.Raise)):del b[i+1:];break
  return n
 def visit_BoolOp(self,n):
  self.generic_visit(n)
  v=[]
  for x in n.values:
   if isinstance(x,A.Constant) and isinstance(x.value,bool):
    if x.value==isinstance(n.op,A.Or):return x
   else:v.append(x)
  if not v:return n.values[-1]
  n.values=v
  return n if len(v)>1 else v[0]
 def visit_If(self,n):
  self.generic_visit(n)
  if isinstance(n.test,A.Constant):return n.body if n.test.value else n.orelse
  return n
 visit_IfExp=visit_If
 def visit_Expr(self,n):
  self.generic_visit(n)
  if isinstance(n.value,A.Constant) and not isinstance(n.value.value,str):return None
  return n
for f in [*P('harness').glob('*.py'),P('connect_agent.py')]:
 s=f.read_text();orig=s
 if f.stem=='pk_server':
  cut('def may_help','def _visual_signature')
  cut('async def announce','def create_backend')
  s=s.split('async def service')[0]
  cut('wait: bool=', 'submit_margin_ms:')
  cut('enable_arc_search: bool=',') -> None:')
  cut('build_solver_registry(sandbox=', '        self.submit_margin_ms', 'build_solver_registry(sandbox=sandbox)\n')
  cut("        if phase == 'preview':\n            await session.on_event", "        if phase != 'answer'")
  s=s.replace('if not self.game and','if False and').replace('if self.game:', 'if True:').replace('(self.game or False)','True').replace('if self.game and','if True and')
  s=re.sub(r'^ +(?:self.opponent = hybrid.Opponent\(\)|session.opponent = self.opponent)\n','',s,flags=re.M)
  s=s.replace('    tokenizer = None\n    if model:', '    if not model:\n        raise ValueError("model path required")\n    if True:')
 if f.stem=='connect_agent':
  s=re.sub("    parser.add_argument\\('--(wait|help-if-free)'.*\n",'',s)
  cut(', wait=args.wait', '\n                await handler.play',')')
  s=s.replace('pk.SandboxPool','SandboxPool')
  s='from harness.sandbox import SandboxPool\n'+s
 if f.stem=='solvers':
  s=s.replace('if size:', 'if False:').replace("if mode in ('clauses', 'forward', 'anchor', 'title'):","if True:").replace('choose(session, best, mode)','choose(session, best)').replace("max(1, min(3, int('3')))","3")
  cut('def build_solver_registry(', 'def get_solver',"""def build_solver_registry(sandbox=None):
    from harness.arc_search import ArcProgramSearch
    engine = ArcProgramSearch()
    return {
        'arc': ArcSolver(sandbox=sandbox, program_search_fn=engine.search_programs, d4_vote_fn=engine.vote_d4, search_budget_s=4.0),
        'picture': PictureSolver(sandbox=sandbox),
        'poem': PoemSolver(sandbox=sandbox),
        'riddle': RiddleSolver(sandbox=sandbox),
        'math': MathSolver(sandbox=sandbox, math_multi_calc=True),
        'code': CodeSolver(sandbox=sandbox, code_codet=True),
        'cast': CastSolver(sandbox=sandbox, cast_temperature=2.394996992501495, cast_ensemble=True),
        'object': ObjectSolver(sandbox=sandbox, object_policy='neural'),
    }

""")
  cut('def get_solver','def create_session_for_question')
 if f.stem=='verse_recall':
  s=s.replace('choose(session, direct, mode)','choose(session, direct)').replace("mode in ('anchor', 'title')",'True').replace("if mode == 'title':","if True:").replace("'verse_' + mode","'verse_title'").replace("mode == 'clauses'","False").replace('if not backward_mode:', 'if True:').replace('if backward_mode else','if False else')
 if f.stem=='arc_search':
  s=s.split('def duplicate_program')[0].replace('if duplicate_program(prog, seen_programs):','if False:').replace('if failures and','if False and')
 if f.stem=='native_gate':
  cut('def active(', 'def settings')
  s=s.replace('not active(', 'not active(')
 if f.stem=='hybrid_decision':s=s.split('def difficulty')[0]
 if f.stem=='session':cut('    async def buzz_until_deadline','    def should_buzz')
 tree=A.parse(s);old=A.dump(tree);tree=Trim().visit(tree)
 if old!=A.dump(tree):s=A.unparse(tree)+'\n'
 if s!=orig:f.write_text(s,newline='\n')
for f in P('tests').glob('test*.py'):
 lines=(root/f).read_text().splitlines()
 def take(*ranges):return '\n'.join(x for i,x in enumerate(lines,1) if any(a<=i<=b for a,b in ranges) and 'monkeypatch.setenv' not in x)+'\n'
 if 'game_policy' in f.name:
  s=take((1,13))+'\ndef test_policy():\n    assert isinstance(pk_server.MatchSessionHandler(None).game,g.Opponent)\n'+take((27,999))
 elif 'connect' in f.name:
  s=take((1,104),(106,107),(111,999))
 elif 'compliant' in f.name:
  s=take((1,12),(14,15),(25,33),(44,59),(62,79),(93,108),(123,126),(129,141),(144,164),(166,172),(177,999))
  s=s.replace(', v8, v10','').replace('def test_calc(monkeypatch, on):','def test_calc():\n    on=True').replace('def test_picture(monkeypatch, on):','def test_picture():\n    on=False')
 else:
  s=take((1,13),(24,29),(45,59),(78,89),(139,149),(196,202),(207,207),(211,215))
 print(f)
 f.write_text(s,newline='\n')
