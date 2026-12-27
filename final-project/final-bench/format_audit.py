import asyncio, ast, collections, csv, json, re, sys
from pathlib import Path
from types import SimpleNamespace
from cases import cases
sys.path[:0]=['../final-project-arena','full/benchmark/eval16']
from lmfs_eval import grading
cards={t['id']:SimpleNamespace(**c) for t,c in cases()}
models=['Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus','ecnu-max']
prior={(r['model'],r['id']):r for r in csv.DictReader(open('details-reviewed.csv',encoding='utf-8-sig'))}
def short_candidates(a,k):
    # Only syntactic wrappers, explicit final answers and the first answer line.
    source=a.strip()
    source=re.sub(r'^\s*(?:答案|谜底|最终答案|答|answer|final answer)(?:是|为)?\s*[:：]\s*','',source,flags=re.I)
    variants=[source]
    lines=source.splitlines()
    if lines:
        variants.append(lines[0])
    variants.extend(re.findall(r'(?:最终答案|答案|谜底|final answer)\s*(?:是|为)?\s*[:：]\s*([^\n]+)',a,flags=re.I))
    for v in variants:
        v=v.strip().strip(' *`"“”')
        yield v
        if k=='math':
            m=re.fullmatch(r'([-+]?\d+(?:\.\d+)?)\s*(?:°|度|个|厘米|cm|米|m|平方厘米|cm²|%)?\s*[。.]?',v,flags=re.I)
            if m:yield m[1]
def poem_candidates(a):
    lines=a.splitlines()
    # Complete consecutive lines, with optional heading or repeated stanza removed.
    for start in range(len(lines)):
        for end in range(start+1,min(len(lines),start+50)+1):
            yield '\n'.join(lines[start:end])
def code_candidate(a, prompt):
    signature=re.search(r'def\s+(\w+)\s*\(',prompt)
    if not signature:return None
    name=signature[1]
    fenced=re.findall(r'```(?:python|py)?\s*\n(.*?)```',a,re.S|re.I)
    lines=a.splitlines()
    for s in fenced:
        try: tree=ast.parse(s)
        except SyntaxError: continue
        if any(isinstance(n,ast.FunctionDef) and n.name==name for n in tree.body):return s
    # Remove only trailing non-Python text, retaining an initial syntactically valid program.
    for end in range(len(lines)-1,0,-1):
        text='\n'.join(lines[:end])
        try: tree=ast.parse(text)
        except (SyntaxError,ValueError):continue
        if any(isinstance(n,ast.FunctionDef) and n.name==name for n in tree.body):return text
    return None
async def main():
    rows=[]
    sem=asyncio.Semaphore(3)
    async def process(m,r):
        k=r['kind']; c=cards[r['id']]; a=r['answer']; p=prior[m,r['id']]
        result=dict(model=m,id=r['id'],kind=k,original_status=p['status'],original_reason=p['reason'],review_result=p['review_result'],wrapper='',recovered=False,extracted='',answer=a)
        if k=='arc':return None
        if not a.strip():
            result['wrapper']='empty_output'
            return result
        if k=='code':
            if a.lstrip().startswith('```'):result['wrapper']='code_fence'
            if p['reason']=='syntax':
                candidate=code_candidate(a,c.prompt)
                if candidate and candidate.strip()!=a.strip():
                    async with sem:
                        status,reason=await grading.code_grade(candidate,c.reference,True)
                    if status=='correct':
                        result.update(wrapper='code_extraction',recovered=True,extracted=candidate)
                    else:result['wrapper']='syntax_failure'
                else:result['wrapper']='syntax_failure'
            return result
        if p['status']=='correct':return result
        if k=='poem':
            candidates=poem_candidates(a)
        else:candidates=short_candidates(a,k)
        for value in candidates:
            if not value or value==a:continue
            if k=='object':
                ok=grading.norm(value) in grading.aliases(k,c.reference)
            else:ok=grading.grade(c,value,False)[0]=='correct'
            if ok:
                result.update(wrapper='answer_extraction',recovered=True,extracted=value)
                break
        if not result['wrapper']:
            if p['reason']=='number_format':result['wrapper']='invalid_number'
            elif p['review_result']=='accepted_equivalent':result['wrapper']='semantic_equivalent'
        return result
    for m in models:
        data=[json.loads(l) for l in Path(m+'.jsonl').read_text(encoding='utf8').splitlines()]
        model_rows=await asyncio.gather(*(process(m,r) for r in data))
        rows.extend(r for r in model_rows if r is not None)
        print(m,collections.Counter((r['kind'],r['wrapper']) for r in model_rows if r and r['wrapper']),flush=True)
    with open('format-audit.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
asyncio.run(main())
