"""Teacher re-solves and tests. Admit an alternate solution only after executable agreement."""
from pool import *
from harness.code_codet import filter_generated_asserts,extract_func_signature
from harness.sandbox import SandboxPool
import ast,tarfile,shutil
gate=Gate(HERE/'b5')
gate.hist_images.clear()
rng=random.Random(2026122402)
sources={r['id']:r for tag in ('q4_text','replay') for r in load(HERE/tag/'train.jsonl') if r['kind']=='code'}
blind=load(HERE/'challenge_answers.jsonl')
assert set(x['id'] for x in blind)==set(sources) and len(blind)==len(sources)
outcome=Counter()
with SandboxPool(1) as sb:
    for ans in blind:
        r=sources[ans['id']]
        assert r['meta']['split']=='train'
        code=pp.strip_markdown_fences(ans.get('code') or '')
        if ans['finish']!='stop' or not code:
            outcome['truncated_or_empty']+=1
            continue
        try:tree=ast.parse(code)
        except SyntaxError:
            outcome['invalid']+=1
            continue
        if any(not isinstance(n,(ast.FunctionDef,ast.Import,ast.ImportFrom)) for n in tree.body):
            outcome['extra_top_level']+=1
            continue
        tests=r['meta']['tests']
        check=sb.verify_code(code,tests)
        if check['status']!='done' or check['passed']!=len(tests):
            outcome['failed_tests']+=1
            continue
        outcome['verified']+=1
        if len(code)<=max(240,len(r['target'])*1.3) and len(code)<920:
            gate.add(row('code',r['meta']['group_id'],r['prompt'],code,source='Q4_rechecked',origin=r['id'],tests=tests),'train')
        sign=extract_func_signature(r['prompt'])
        if not sign:continue
        name,arity=sign
        kept,_=filter_generated_asserts(tests,name,arity,tier='gold')
        if len(kept)<3:continue
        core=r['prompt'].removeprefix('[CODE]\n').split('\n\n请从头输出完整可执行')[0].replace('\n\n要求实现的函数签名：','').strip()
        ls=[a.line for a in kept]
        edge=outcome['verified']%2
        ls.sort(key=lambda l:(bool(re.search(r'\[\]|-\d|\(0\b|None',l))!=edge,len(l)))
        tip='合法的边界单元测试（空值、单元素、负数或零等）' if edge else '常规单元测试'
        quote=chr(96)
        prompt=f'[TEST]\n题目：\n{core}\n\n请写出3条{tip}，每行一条 {quote}assert {name}(...) == ...{quote}。\n不要使用浮点精确相等，不要导入随机/时间/文件模块，不要解释。\n答案：'
        label='\n'.join(ls[:3])
        if len(label)<520 and sb.verify_code(r['target'],ls[:3])['passed']==3:
            gate.add(row('code',r['meta']['group_id'],prompt,label,source='verified_asserts',origin=r['id']),'train')
print(outcome,flush=True)
def add_image(r,folder):
    f=HERE/folder/r['image']
    assert r['meta']['split']=='train' and v3.file_sha256(f)==r['meta']['image_sha256']
    d=gate.out/r['image']
    d.parent.mkdir(exist_ok=True,parents=True)
    if not d.exists():shutil.copyfile(f,d)
    gate.add(r,'train')
geo={r['id']:r for r in load(HERE/'geometry/train.jsonl')}
for rec in load(HERE/'vision_results/math_codes.jsonl'):
    r=geo[rec['id']]
    src=rec['code']
    try:
        code=ast.unparse(ast.parse(src))
    except SyntaxError:continue
    if len(code)>360 or code==r['target']:continue
    x=dict(r,id=r['id']+'_q4b',target=code)
    add_image(x,'geometry')
for d,s in [('pictures','vision_results'),('symbols','symbol_results')]:
    keep=set(json.loads((HERE/s/'picture_ids.json').read_text('utf8')))
    for r in load(HERE/d/'train.jsonl'):
        if r['id'] in keep:add_image(r,d)
for r in load(HERE/'extra60/train.jsonl'):
    if r['kind']=='arc':gate.add(r,'train')
replay=load(HERE/'s2/train.jsonl')
rng.shuffle(replay)
for k,n in dict(arc=80,riddle=70,cast=80,poem=150,object=65).items():
    for r in [x for x in replay if x['kind']==k][:n]:
        if r['image']:add_image(r,'s2')
        else:gate.add(r,'train')
rng.shuffle(gate.rows)
gate.save()
(gate.out/'challenge_stats.json').write_text(json.dumps(dict(teacher=outcome,prefix=Counter(r['prefix'] for r in gate.rows)),indent=2))
with tarfile.open(HERE/'b5.tgz','w:gz',compresslevel=1) as t:
    for n in ['train.jsonl','manifest.json','challenge_stats.json',*sorted({r['image'] for r in gate.rows if r['image']})]:
        t.add(gate.out/n,arcname='b5/'+n)
print(v3.file_sha256(HERE/'b5.tgz'))
