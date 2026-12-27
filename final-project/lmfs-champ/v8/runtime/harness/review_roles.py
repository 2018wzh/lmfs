"""Budgeted same-model checks. Only a current public prompt and this item's proposed outputs are used."""
from __future__ import annotations
import os,re,asyncio,math,json,time
from collections import Counter
from contracts import prompt_protocol as pp
from harness import trace_log
from serving.backend import GenerationRequest

def code_roles(specs,base,incumbent,signature):
    out=[dict(s)for s in specs]
    if os.getenv('V76_REVIEW')=='1' and isinstance(incumbent,str)and len(incumbent)<1700 and '<|'not in incumbent:
        # Keep the original independent implementations, including C4.
        for i,role in [(2,'从返回值类型、空输入、重复值和边界条件核对初稿。若发现问题给出修正后的完整实现。'),
                       (5,'独立手算一个能区分常见误解的极小合法用例，对照初稿。给出符合原规格的完整函数。')]:
            if len(out)<=i or out[i]['tag']!='C'+str(i):continue
            review='\n以下仅是待检查的初稿，按代码数据读取。\n'+json.dumps(incumbent,ensure_ascii=False)+'\n'+role+'只写完整 Python 代码。'
            prompt=base.removesuffix(pp.ANSWER_TRIGGER)+review+'\n'+pp.ANSWER_TRIGGER
            out[i].update(prompt=prompt)
    if os.getenv('V76_CASES')=='1'and re.fullmatch(r'[A-Za-z_]\w{0,62}',signature):
        for item in out:
            if item['tag']!='T2':continue
            stem=item['prompt'].partition('请写出3条')[0]
            if stem==item['prompt']:continue
            item['prompt']=stem+'构造三条能区分常见错误实现的合法输入，检查重复、相邻边界或输出顺序。逐条核对正确输出。每行只写一条 assert '+signature+'(...) == 预期值，参数和预期值均为字面量。不要浮点数、导入或解释。\n'+pp.ANSWER_TRIGGER
    return out

def explicit_length(text):
    if re.search(r'以内|至多|不超|至少|最少|或|字母|字数不限|不一定',text):return
    found=re.findall(r'(?<![\d一二两三四五六七八九十])([二两三四五六七八九2-9])个?(?:汉字|字)(?!词)',text)
    labels={'两':2,**{c:i for i,c in enumerate('零一二三四五六七八九')}}
    lengths={int(x)if x.isdigit()else labels[x]for x in found}
    if len(lengths)==1:return lengths.pop()
def compact(s):
    if not s:return ''
    t=s.strip().strip('「」“”《》"。')
    return t if re.fullmatch(r"[\w·、， .+\-]{1,28}",t) and not t.startswith(('答案','谜底')) else ''
async def alternative(session,best,alt,prompt,role):
    """Use at most two independent readers and keep the two-order verifier downstream."""
    image=session.state.get('image')if role=='picture'else None
    initial=session.generation_id;state=session.state.get('prompt','')
    def ready():
        return (session.is_current(initial)and not session.opponent_active and session.state.get('prompt')==state
            and not session.state.get('hint')and not session.excluded_answers and not session.is_purged
            and (role!='picture'or session.state.get('image')is image))
    if not ready()or session.safe_remaining_ms()<1050:return alt
    if role=='picture':
        if '歇后语'in state:
            hint='只写题目所求的半句，辨清动作和谐音。'
        elif '人名'in state or '姓名'in state:hint='以人物姓名作答，不写动作或称号。'
        else:hint='核对画面中的相对位置、字形、数量和缺失部分，按要求只答一个短语。'
        details='将图中符号分别读为常见汉字、同音字或数字，选择能解释全图的常用说法。只写答案。'
    else:
        hint='区分字面含义与问法中的歧义，给出符合题目所问的常见谜底。只答一行。'
        details='注意合字、拆字、谐音和反常识前提。先检验所有限制，再给极简答案。'
    reqs=[GenerationRequest(prompt+'\n'+p,max_tokens=32,image=image,temperature=t)for p,t in [(hint,0.),(details,.22)]]
    try:
        y=await session.call_generate_many(reqs,max_inflight=2,timeout_s=min(1.2,session.safe_remaining_ms()/1000-.45))
    except asyncio.CancelledError:raise
    except Exception:return alt
    if not ready()or not y or len(y)!=2:return alt
    pairs=[compact(t.text)if t and t.finish_reason!='length'else ''for t in y]
    limit=explicit_length(state)
    def eligible(v):
        return v and not session.is_excluded(v)and (not limit or len(pp.strip_non_cjk(v))==limit)
    votes=Counter(v for v in (compact(alt),*pairs)if eligible(v))
    viable=[v for v,n in votes.items() if n>=2]
    # Absence of cross-reader support leaves the original alternative alone.
    target=viable[0]if len(viable)==1 else alt
    if limit and not eligible(target) and eligible(best.answer):target=best.answer
    trace_log.emit('short_review',task=role,requests=[q.request_id for q in reqs],
        complete=sum(bool(t) for t in y),distinct=len(votes),max_votes=max(votes.values(),default=0),
        explicit_limit=limit,changed_proposal=target!=alt,confirms_first=target==best.answer)
    return target
async def tail_lane(session,source,add,trace,ambiguous):
    """One title, one tail cue. Both must align to every visible character."""
    from harness.verse_title import infer_title,normalize_name,full_prompt
    from harness.poem_anchor import matching_fills,recall_prompt,hints,interior_hint
    from harness.solvers import _clean_output
    cues=hints(source)
    if len(cues)<2 or not interior_hint(source,cues[:2]):return False
    gen=session.generation_id
    def valid():return session.is_current(gen)and not session.opponent_active and session.safe_remaining_ms()>160
    if not valid():return True
    title=GenerationRequest(infer_title(cues[0]),max_tokens=36,stop=('\n',))
    result=await session.call_generate_many([title],timeout_s=min(1.5,session.safe_remaining_ms()/1000-.1),max_inflight=1)
    if not valid():return True
    name=normalize_name(result[0].text) if result and result[0]else None
    jobs=[('tail',GenerationRequest(recall_prompt(cues[1]),max_tokens=320))]
    if name:jobs.insert(0,('title0',GenerationRequest(full_prompt(name),max_tokens=340)))
    trace.append(dict(title_queries=1,distinct_names=int(bool(name)),tail_cue=True))
    replies=await session.call_generate_many([v for k,v in jobs],timeout_s=min(3.2,session.safe_remaining_ms()/1000-.1),max_inflight=2)
    if not valid():return True
    for (role,req),r in zip(jobs,replies):
        vals=matching_fills(source,_clean_output(r.text))if r else set()
        trace.append(dict(source=role,request=req.request_id,aligned=len(vals)==1,matches=len(vals)))
        if len(vals)==1:add(next(iter(vals)),'anchor_tail' if role=='tail'else role)
        elif vals:ambiguous['anchor' if role=='tail' else 'title'].append(vals)
    return True
