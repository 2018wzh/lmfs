"""可选离线自检，仅解析文本及 Python 语法，绝不执行题目中的代码。"""
import ast
import json
import math
import sys
from collections import Counter
from pathlib import Path, PureWindowsPath

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def present(item, *keys):
    for k in keys:
        need(isinstance(item.get(k), str) and item[k].strip(), '缺少文本字段 '+k)

def grid(g):
    need(isinstance(g,list) and 1<=len(g)<=30, '网格高度不合法')
    need(all(isinstance(a,list) and 1<=len(a)<=30 and len(a)==len(g[0]) for a in g),'网格行宽不合法')
    need(all(type(c) is int and 0<=c<=9 for a in g for c in a),'网格应为 0–9 的整数')

def numeric(x):
    need(type(x) in (float,int,str), '答案必须为数字')
    need(math.isfinite(float(x)), '答案必须有限')

def check(r, folder):
    need(isinstance(r,dict),'每行必须是 JSON 对象')
    present(r,'id','group_id','kind','prompt','source')
    kind=r['kind']
    need(kind in ('picture','math','arc'),'不支持该 kind')
    m=r['meta']
    need(isinstance(m,dict),'meta 必须是对象')
    if kind=='arc':
        present(m,'rule','wrong_rule','program')
        grid(r['answer'])
        examples=m['examples']
        hidden=m['private_checks']
        need(isinstance(examples,list) and 3<=len(examples)<=5,'需要 3–5 个示例')
        need(isinstance(hidden,list) and len(hidden)>=2,'至少 2 个私有测试')
        need(type(m['counterexample']) is int and 1<=m['counterexample']<=len(examples),'反例编号从 1 开始')
        grid(m['test_input'])
        seen={repr(m['test_input'])}
        for pair in examples+hidden:
            grid(pair['input']);grid(pair['output'])
            need(repr(pair['input']) not in seen,'输入网格重复')
            seen.add(repr(pair['input']))
        tree=ast.parse(m['program'])
        need(any(isinstance(n,ast.FunctionDef) and n.name=='transform' and len(n.args.args)==1 for n in tree.body),'缺少单参数 transform')
        return
    image=r.get('image','')
    if image:
        need(isinstance(image,str) and '\\' not in image and not PureWindowsPath(image).drive,'图片路径请用相对路径和正斜线')
        path=(folder/image).resolve()
        need(not Path(image).is_absolute() and path.is_relative_to(folder) and path.is_file() and path.suffix.lower()=='.png','图片不存在或路径越界')
        with path.open('rb') as f:
            need(f.read(8)==b'\x89PNG\r\n\x1a\n','图片不是 PNG')
    else:
        present(m,'scene')
    if kind=='picture':
        present(r,'answer')
        present(m,'subtype','visual_clue')
        need(isinstance(r.get('aliases',[]),list) and all(isinstance(s,str) for s in r.get('aliases',[])),'aliases 必须是字符串数组')
    else:
        numeric(r['answer'])
        present(m,'topic','solution','calc','unit','rounding')
        need(any(isinstance(x,ast.Name) and x.id=='result' and isinstance(x.ctx,ast.Store) for x in ast.walk(ast.parse(m['calc']))),'请在计算脚本中写 result')
        present(m['variant'],'change')
        numeric(m['variant']['answer'])
def main():
    path=Path(sys.argv[1] if len(sys.argv)>1 else 'items.jsonl').resolve()
    ids=set();counts=Counter();groups=set();errors=0
    with path.open(encoding='utf-8-sig') as f:
        for n,line in enumerate(f,1):
            if not line.strip():continue
            try:
                need(len(line)<=200000,'单行过长')
                r=json.loads(line)
                check(r,path.parent)
                need(r['id'] not in ids,'题号重复')
                ids.add(r['id']);groups.add(r['group_id']);counts[r['kind']]+=1
            except (KeyError,TypeError,ValueError,SyntaxError,OSError,OverflowError,RecursionError) as e:
                print('行',n,str(e)[:120]);errors+=1
    print('格式合格',dict(counts),'同源组',len(groups),'错误',errors)
    return int(bool(errors) or not ids)
if __name__=='__main__':
    raise SystemExit(main())
