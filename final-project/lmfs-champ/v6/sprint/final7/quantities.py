"""Conservative independent arithmetic from the current item's visible data literals.
No program execution, reference answers, lookup data or cross-question state."""
from __future__ import annotations
import ast,collections,re,unicodedata
from harness import trace_log
from contracts import prompt_protocol as pp

def classify(prompt):
    if not isinstance(prompt,str)or len(prompt)>1400:return
    text=' '.join(unicodedata.normalize('NFKC',prompt).casefold().split())
    has=lambda p:bool(re.search(p,text))
    if text.count('?')>1 or has(r'\b(?:diagonal(?:ly)?|weighted|blocked|obstacles?|round(?:ed)?|probability|parity|only if|discount|cost per|jump|wrap|modulo|repeat|toroidal)\b|斜向|对角|障碍|取余|跳跃|小数|概率|四舍五入|重复|每次可[以]?移动\d'):return
    high=has(r'\b(?:max(?:imum)?|largest|greatest|highest|biggest|most)\b|最大|最高|最多')
    low=has(r'\b(?:min(?:imum)?|smallest|least|lowest|fewest)\b|最小|最低|最少')
    if high and low:return
    order='max'if high else 'min'if low else None
    if (low and has(r'\b(?:moves?|moved|transfer(?:s|red)?|redistribute[ds]?|relocate[ds]?|shift(?:s|ed)?)\b|搬|移|转|调配')
        and has(r'(?:equal(?:ly|ize|ise)?|same (?:number|height|amount)|均分|相同|相等|一样多|一样高|平均分)')
        and has(r'\b(?:balls?|cubes?|blocks?|piles?|heaps?|stacks?|boxes|heights?|counts?|marbles?|tokens?|columns?|counters?|coins?|bricks?|objects?|items?)\b|柱|块|球|币|堆|箱|盒|物品')
        and not has(r'\b(?:adjacent|distance|left|right|swap\w*|discard\w*|add\w*|remov\w*|two at|more than one|per step|pair|exchange\w*|unit cost)\b|相邻|交换|代价|丢弃|距离|增加|减少|取走|左右|移除')):
        return 'balance'
    if (has(r'\b(?:faces?|surface area)\b|外露|表面积|面数')and has(r'cubes?|正方体|方块|立方体')
        and has(r'stacks?|height|layer|top view|俯视|高度|堆叠|叠放|层数|柱')
        and not has(r'\b(?:remove|add|paint(?:ed)?|front|side view|projection|three directions|directions|cm|inches|volume)\b|侧视|正视|涂|移去|拿走|体积|厘米|改变')):
        top=has(r'(?:exclude|excluding|except|without|not (?:including|counting)).{0,28}(?:bottom|table|ground|base)|(?:不计|不算|不包括|除去).{0,6}(?:底|地面|桌面)')
        all_faces=has(r'(?:including|include|count) (?:the )?(?:bottom|underside|base)|(?:含|包括|算上)底')
        if has(r'\b(?:side length|edge length)\b|棱长|边长')and not has(r'side length (?:of )?1\b|棱长(?:为|是)?1(?![\d.])'):return
        if top:return 'top_surface'
        if all_faces:return 'surface'
        return
    if (has(r'perimeter|周长')and has(r'blue|蓝')and has(r'\b(?:unit|side (?:length )?1)\b|单位|边长为?1')
        and has(r'holes|including (?:the )?interior|内边|内孔') and not has(r'excluding|except|only outer|不计|不包含')):
        return 'perimeter'
    if not order:return
    if (has(r'right or down|down or right|向?右或向?下|向?下或向?右')and has(r'sum|总和|数字之和|数之和|和最')
        and has(r'(?:one|1) (?:step|square|cell|grid|unit)|[一1]格')
        and has(r'(?:including|include|count)(?: (?:the|both))* (?:endpoints|start)|含起|包括起|包含起|起点和终点.*计|首尾|两端都')
        and not has(r'\b(?:except|not|without|passing through|must pass|can also|up|left or)\b|不能|不可|必须经过|不含|除外|不计')):
        if has(r'(?:upper|top)[ -]left.*(?:lower|bottom)[ -]right|左上.*右下'):return order+'_path'
        if has(r'green|绿色|绿格')and has(r'red|红色|红格'):return order+'_marked'
    if has(r'each (?:horizontal )?row|every (?:horizontal )?row|每一?行') and has(r'sum|之和|总和') and has(r'pick|select|choose|选|挑|取'):
        if not has(r'column|列|distinct|different|重复|排序|相邻|different|twice|second'):return order+'_row'
    if (has(r'adjacent|neighbors?|neighbours?|相邻|邻接')and has(r'horizontal|left and right|横|左右')
        and has(r'vertical|up and down|纵|上下')and has(r'\btwo\b|a pair|一对|两个|两格|两数')
        and not has(r'all pairs|number of|how many|几对|多少对|每对|distinct|different|相同|相异|nonzero')):
        ops=[k for k,r in [('add',r'\bsum\b|之和|数字和|和最'),('mul',r'\bproduct\b|乘积|之积'),('gap',r'absolute difference|差的绝对值|绝对差')]if has(r)]
        if len(ops)==1:return order+'_pair_'+ops[0]

def literals(text,vector):
    """Recover a complete literal even if a later loop was cut off. Ignore comments and strings."""
    text=pp.strip_markdown_fences(text or '')[:4096]
    choices=set()
    for m in re.finditer(r'(?m)^[ \t]*[a-zA-Z]\w{0,38}[ \t]*=[ \t]*(?=\[)',text):
        if text[:m.start()].count('"""')%2 or text[:m.start()].count("'''")%2:continue
        s=text[m.end():];depth=0
        for i,c in enumerate(s[:1800]):
            if c not in '0123456789-,[] \n\r\t':break
            depth+=(c=='[')-(c==']')
            if depth>2:break
            if not depth:
                if s[i+1:].lstrip(' \t')[:1]not in ('','\n','\r','#',';'):break
                try:q=ast.literal_eval(s[:i+1])
                except (ValueError,TypeError,SyntaxError,RecursionError):break
                good=lambda v:type(v)is int and abs(v)<=100000
                if vector:
                    if 3<=len(q)<=30 and all(good(x)and x>=0 for x in q):choices.add(tuple(q))
                elif (2<=len(q)<=16 and all(type(r)is list and 2<=len(r)<=16 and len(r)==len(q[0]) and all(good(x)for x in r) for r in q)):
                    choices.add(tuple(map(tuple,q)))
                break
    return choices

def opposite_marks(img):
    # A coloured question needs two unambiguous opposite corner markers.
    from harness.visual_recheck import read_public_image
    import numpy as np
    try:
        im=read_public_image(img)
        im.thumbnail((480,480))
        a=np.asarray(im,dtype=np.int16)
        r,g,b=a.transpose(2,0,1)
        red=(r-np.maximum(g,b)>27)&(r>90)
        green=(g-np.maximum(r,b)>19)&(g>70)
        h,w=red.shape
        def position(mask):
            y,x=np.nonzero(mask)
            if len(x)<max(20,.0008*h*w)or len(x)>.27*h*w:return
            if (x.max()-x.min())>.45*w or (y.max()-y.min())>.45*h:return
            cx=(x.mean()+.5)/w;cy=(y.mean()+.5)/h
            if cx<.35 and cy<.35:return 'tl'
            if cx>.65 and cy>.65:return 'br'
        return {position(red),position(green)}=={'tl','br'}
    except Exception:return False

def calculate(task,a,image=None):
    if task=='balance':
        mean,rem=divmod(sum(a),len(a))
        if rem or not any(a):return
        more=sum(max(v-mean,0)for v in a)
        less=sum(max(mean-v,0)for v in a)
        return more if more==less else None
    h,w=len(a),len(a[0])
    if task in ('surface','top_surface','perimeter'):
        if any(v<0 or v>(1 if task=='perimeter' else 999) for r in a for v in r):return
        count=sum(v>0 for r in a for v in r)
        if not count:return
        z=count*{'surface':2,'top_surface':1,'perimeter':0}[task]
        for rows in (a,zip(*a)):
            for r in rows:z+=sum(abs(x-y)for x,y in zip((0,*r),(*r,0)))
        return z
    op=max if task.startswith('max_')else min
    if task.endswith('_row'):return sum(map(op,a))
    if task.endswith(('_path','_marked')):
        if task.endswith('_marked') and not opposite_marks(image):return
        # Reverse DP uses one valid successor at each boundary.
        d={}
        for i in reversed(range(h)):
            for j in reversed(range(w)):
                succ=[d[x]for x in ((i+1,j),(i,j+1)) if x in d]
                d[i,j]=a[i][j]+(op(succ) if succ else 0)
        return d[0,0]
    if '_pair_'in task:
        f={'add':lambda x,y:x+y,'mul':lambda x,y:x*y,'gap':lambda x,y:abs(x-y)}[task.split('_')[-1]]
        return op(f(x,y)for grid in (a,zip(*a))for r in grid for x,y in zip(r,r[1:]))

def propose(session,baseline,outputs):
    task=classify(session.state.get('prompt'))
    def finish(status,ret=None,**data):
        trace_log.emit('quantity_check',task=task,status=status,**data)
        return baseline if ret is None else ret
    if task is None:return finish('out_of_scope')
    if session.opponent_active or session.state.get('hint')or session.safe_remaining_ms()<220:return finish('expired')
    groups=collections.defaultdict(list)
    for i,text in enumerate(outputs):
        values=literals(text,task=='balance')
        if len(values)==1:groups[next(iter(values))].append(i)
    if len(groups)!=1:return finish('missing'if not groups else 'disagreement',groups=len(groups))
    facts,slots=next(iter(groups.items()))
    if len(slots)<2:return finish('insufficient')
    answer=calculate(task,facts,session.state.get('image'))
    if answer is None or session.is_excluded(str(answer))or session.safe_remaining_ms()<90:return finish('unsupported')
    prior=baseline.get('chosen')
    from harness.math_guard import numeric_equal
    same=bool(prior)and numeric_equal(str(answer),str(prior))
    return finish('confirmed'if same else 'recomputed',dict(baseline,chosen=str(answer),valid=True,confidence=.965,source='quantity_'+task,
        facts_verified=True),slots=slots,rows=len(facts),cols=1 if task=='balance' else len(facts[0]),same=same)
