"""Additional typed verifiers: inspect only the current grid or corroborated literal observations."""
import ast,collections,re,unicodedata,time
from decimal import Decimal
from contracts import prompt_protocol as pp
from harness import trace_log
from harness.visual_recheck import read_public_image

def _rulings(v):
    import numpy as np
    u=np.flatnonzero(v)
    if len(u)<3:return
    parts=np.split(u,np.flatnonzero(np.diff(u)>1)+1)
    if not 3<=len(parts)<=48:return
    centers=np.array([.5*(p[0]+p[-1])for p in parts])
    steps=np.diff(centers)
    width=float(np.median(steps))
    if width<6 or max(abs(steps-width))>max(1.8,width*.075)or max(map(len,parts))>width*.30:return
    return np.rint(centers).astype(int),width,parts
def ruled_shape(image,require_blank=True):
    if not image:return
    import numpy as np
    try:
        im=read_public_image(image)
        if max(im.size)>1400:im.thumbnail((1400,1400))
        a=np.array(im.convert('L'),dtype=np.uint8)
    except Exception:return
    ink=a<164
    h,w=ink.shape
    y=_rulings(ink.sum(1)>=w*.45);x=_rulings(ink.sum(0)>=h*.35)
    if x is None or y is None:return
    xs,dx,px=x;ys,dy,py=y
    if min(dx,dy)/max(dx,dy)<.90:return
    # Each grid line and each join must be present. The interior may not contain labels or shaded cells.
    if any(not ink[p,xs[0]:xs[-1]+1].any(axis=0).all()for p in py):return
    if any(not ink[ys[0]:ys[-1]+1,p].any(axis=1).all()for p in px):return
    if require_blank:
        rows=np.zeros(h,bool);cols=np.zeros(w,bool)
        for j,s in enumerate(py[:-1]):rows[s[-1]+2:py[j+1][0]-1]=True
        for j,s in enumerate(px[:-1]):cols[s[-1]+2:px[j+1][0]-1]=True
        if not rows.any() or not cols.any() or (a[np.ix_(rows,cols)]<218).any():return
    return len(ys)-1,len(xs)-1

def histogram(text):
    try:source=ast.parse(pp.strip_markdown_fences(text or '')[:4800])
    except (SyntaxError,ValueError,RecursionError):return
    def numbers(v):
        return type(v)in(list,tuple)and 2<=len(v)<=80 and all(type(i)is int and abs(i)<=1000000 for i in v)
    vals=[];counts=[];matches=set()
    for node in source.body[:24]:
        if not isinstance(node,ast.Assign)or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):continue
        name=node.targets[0].id.casefold()
        try:value=ast.literal_eval(node.value)
        except (ValueError,TypeError,SyntaxError,RecursionError):continue
        freq=bool(re.search(r'freq|count|hist|occurrence|number_of|人数|频数|次数',name))
        if type(value)is dict and freq and numbers(list(value.keys()))and numbers(list(value.values())):
            matches.add(tuple(sorted(value.items())))
        if numbers(value):
            if freq:counts.append(value)
            elif re.search(r'value|score|mark|age|size|point|^x$|分数|数值|成绩',name):vals.append(value)
    if len(vals)==len(counts)==1 and len(vals[0])==len(counts[0])and len(set(vals[0]))==len(vals[0]):
        matches.add(tuple(sorted(zip(vals[0],counts[0]))))
    if len(matches)!=1:return
    z=matches.pop()
    if any(v<0 or v>50000 for k,v in z)or sum(v for k,v in z)<2:return
    return z
def median(hist):
    count=sum(v for k,v in hist)
    def kth(n):
        for k,v in hist:
            if n<v:return k
            n-=v
        raise ValueError('rank')
    return Decimal(kth((count-1)//2)+kth(count//2))/2
def faces(text):
    rows={}
    try:src=ast.parse(pp.strip_markdown_fences(text or '')[:4800])
    except (SyntaxError,ValueError,RecursionError):return
    for v in src.body[:25]:
        if not isinstance(v,ast.Assign)or len(v.targets)!=1 or not isinstance(v.targets[0],ast.Name):continue
        name=v.targets[0].id.casefold()
        typ='front'if re.search(r'front|showing|正面',name)else'back'if re.search(r'back|reverse|反面|背面',name)else None
        if not typ:continue
        try:a=ast.literal_eval(v.value)
        except (TypeError,ValueError,RecursionError,SyntaxError):continue
        if type(a)in(list,tuple)and 2<=len(a)<=64 and all(type(z)is int and abs(z)<=1000000 for z in a):
            if typ in rows:return
            rows[typ]=tuple(a)
    if len(rows)==2 and len(rows['front'])==len(rows['back']):return rows['front'],rows['back']
def trusted(parse,outputs):
    seen=collections.defaultdict(list)
    for i,txt in enumerate(outputs):
        values=parse(txt)
        if values is not None:seen[values].append(i)
    if len(seen)==1:
        value,slots=next(iter(seen.items()))
        if len(slots)>=2:return value,slots
    return None,[]
def inspect(prompt,image,outputs):
    if not isinstance(prompt,str) or len(prompt)>1350:return
    p=' '.join(unicodedata.normalize('NFKC',prompt).casefold().split())
    has=lambda rx:bool(re.search(rx,p))
    if p.count('?')>1 or has(r'\b(?:probability|average of|after removing|if|weighted|rounded|estimat\w*|blocked)\b|假如|若|概率|保留.{0,4}位|四舍五入|近似|加权'):return
    if has(r'\bmedian\b|中位数') and not has(r'\b(?:mean|mode|lower|upper|change|remove|more|less|interval|range|grouped|estimate|rounded)\b|平均数|众数|下中位|上中位|差|取整|组距|增加|减少'):
        v,s=trusted(histogram,outputs)
        if v is None:return 'median',None,[]
        return 'median',median(v),s
    if (has(r'(?:how many|number of|count the|多少|几个)')and has(r'(?:smallest|unit) squares?|小正方形|单位方格|单位正方形')
        and not has(r'\b(?:except|apart|total area|not|colored|coloured|larger|all sizes|shaded|add|remove|least|most|rotate|diagonal|blue|red|green)\b|阴影|颜色|红|蓝|绿|黄色|黑色|去掉|大小不同|对角|涂|旋转|增加|至少|最多')):
        shape=ruled_shape(image)
        return 'unit_squares',shape[0]*shape[1] if shape else None,[]
    if (has(r'\bdomino(?:es|s)?\b|骨牌')and has(r'(?:number of ways|how many ways|ways to|多少种|几种)')
        and has(r'1\s*(?:x|by|×)\s*2|2\s*(?:x|by|×)\s*1')and has(r'cover|tile|铺满|覆盖')
        and not has(r'different color|same up to|symmetry|rotation|modulo|vertical only|水平放|只能|旋转|对称|等价|取模|至少|限制')):
        shape=ruled_shape(image)
        if shape is None or min(shape)!=2:return 'domino',None,[]
        a,b=1,1
        for i in range(max(shape)):a,b=b,a+b
        return 'domino',a,[]
    if has(r'\b(?:flip|turn over|turned over)\b|翻转|翻面')and has(r'\b(?:sum|total)\b|总和|之和'):
        high=has(r'\b(?:max(?:imum)?|greatest|largest|highest)\b|最大|最高')
        low=has(r'\b(?:min(?:imum)?|smallest|lowest|least)\b|最小|最低')
        if high==low or has(r'\b(?:order|adjacent|product|repeat|at least|cost|pairs?|twice|consecutive|difference)\b|相邻|顺序|连续|重复|最多翻|至少翻|乘积|差值'):return
        m=re.findall(r'\b(exactly|at most) (\d{1,2}) (?:of the )?(?:cards?|tiles?|discs?)\b',p)
        if len(m)!=1:return
        a,s=trusted(faces,outputs)
        if a is None:return 'flip',None,[]
        cnt=int(m[0][1])
        if cnt>len(a[0]):return
        diffs=sorted((y-x for x,y in zip(*a)),reverse=high)
        gains=diffs[:cnt]
        if m[0][0]=='at most':gains=[v for v in gains if (v>0)==high]
        return 'flip',sum(a[0])+sum(gains),s

def propose(session,previous,outputs):
    if previous.get('facts_verified')or session.state.get('hint') or session.is_purged or session.opponent_active or session.safe_remaining_ms()<250:return previous
    t=time.monotonic()
    result=inspect(session.state.get('prompt'),session.state.get('image'),outputs)
    if not result:return previous
    kind,value,slots=result
    use=value is not None and not session.is_excluded(str(value)) and session.safe_remaining_ms()>100
    trace_log.emit('extra_math',rule=kind,usable=use,slots=slots,changed=use and str(value)!=str(previous.get('chosen')),elapsed_ms=round(1000*(time.monotonic()-t),3))
    if not use:return previous
    return dict(previous,valid=True,chosen=str(value),source='independent_'+kind,confidence=.967,facts_verified=True)
