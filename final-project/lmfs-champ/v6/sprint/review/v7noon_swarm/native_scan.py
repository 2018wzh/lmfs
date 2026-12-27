"""Runs inside remote_review.py, only aggregate flags are returned."""
import os
os.environ.update(TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1')
sys.path.insert(0,str(Path('../../.venv-vllm/lib/python3.12/site-packages').resolve()))
from tokenizers import Tokenizer
folder=Path('mb/model')
hashes={f.name:sha256(f.read_bytes()).hexdigest() for f in folder.iterdir() if 'tokenizer' in f.name}
h=sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
for label in runs:
 assert h==json.loads((Path(label)/'report.json').read_bytes())['metadata']['tokenizer_hash']
tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
OPEN,CLOSE=[tok.token_to_id(t) for t in ('<think>','</think>')]
assert (OPEN,CLOSE)==(248068,248069)

assert tok.id_to_token(248044)=='<|endoftext|>' and tok.id_to_token(248046)=='<|im_end|>'
def categories(kind,s):
    s=re.sub(r'</?zoom>',' ',s.lower())
    def hit(regex):
        return bool(re.search(regex,s))
    if kind=='math':
        tests=[
            ('code',r'\b(?:print|import|def|return)\b|python|\x60\x60\x60'),
            ('angle',r'\bangles?\b|degrees?|°|角度|三角|平行线|直角'),
            ('grid',r'\b(?:grid|matrix|paths?|rows?|columns?)\b|网格|矩阵|行列|格子|路径'),
            ('size',r'radius|volume|length|perimeter|area|cm\b|半径|体积|边长|周长|面积'),
            ('ratio',r'ratio|percent|fraction|比例|百分|比值'),
            ('calc',r'\d\s*[+×=*/−-]\s*\d|\\frac|\\times|\bcalculate\b|计算|代入'),
            ('num',r'\d'),
            ('visual',r'image|diagram|picture|figure|图中|看图|图片'),
        ]
    elif kind=='picture':
        tests=[
            ('sound',r'谐音|读音|同音|音近|发音|拼音|pronounc|homophon'),
            ('glyph',r'偏旁|部首|字形|拆字|笔画|汉字|组合成|拆开|字体|文字|字符|character'),
            ('space',r'旁边|左边|右边|下方|上方|中间|左侧|右侧|位置|前面|后面|上下|左右|left|right|below|above|center'),
            ('idiom',r'成语|歇后语|俗语|idiom|proverb'),
            ('name',r'人名|地名|城市|名字|姓名|地点|人物|city|name'),
            ('color',r'颜色|红色|绿色|黄色|蓝色|白色|黑色|colou?r'),
            ('visual',r'image|diagram|picture|figure|photo|drawing|图中|看图|图片|图上|画面|图像|这个图|这张图|上图|原图|这幅图|图里'),
            ('zoom',r'zoom|overlap|inspect|region|crop|enlarg|放大|裁剪|局部|细节|区域'),
            ('object',r'object|symbol|icon|sign|shape|person|物体|图形|标志|图标|符号|人物|小人'),
            ('language',r'chinese|english|meaning|translate|pinyin|中文|汉语|英文|意为|翻译|意思'),
            ('poss',r'could|might|maybe|perhaps|instead|guess|possible|可能|或者|也许|猜|例如|如果|难道'),
            ('riddle',r'answer|question|puzzle|response|谜底|谜语|题目|问题|回答|答案')
        ]
    else:
        tests=[
            ('sound',r'谐音|读音|同音|音近|拼音|发音'),
            ('glyph',r'偏旁|部首|字形|拆字|笔画|汉字|构成|组合成|拆开|字谜'),
            ('word',r'意思|含义|解释|双关|字面|指的是|暗示|联想|形容|象征|谜面'),
            ('poss',r'可能|或者|也许|猜|例如|比如|如果|假设|难道'),
            ('riddle',r'谜底|谜语|脑筋急转弯|题目|问题')
        ]
    return [k for k,rx in tests if hit(rx)][:2]

def metrics(kind,seg,row):
    reqs={q['request_id']:q for q in row['requests'] if q.get('request_id')}
    dispatch={e['request']:e for e in ev(row,'dispatch')}
    response={e['request']:e for e in ev(row,'response')}
    resume,=ev(row,'native_resume')
    rid=seg['continuation']
    assert resume['request']==rid and resume['template_open'] and dispatch[rid]['native_open']
    if kind!='riddle':
        action,=ev(row,'native_action')
        p=seg['preview']
        assert action['request']==p==resume['prior'] and action['prefix_preserved'] and seg['forwarded']
        assert dispatch[p]['images']==1 and dispatch[rid]['images']==resume['image_count']==2
        assert dispatch[p]['image_sha']==seg['original_sha']
        assert sha256(bytes.fromhex(seg['original_sha'])+bytes.fromhex(seg['view_sha'])).hexdigest()==dispatch[rid]['image_sha']
        assert len(reqs[p]['token_ids'])==1 and tok.decode(reqs[p]['token_ids'])==seg['action']==action['region']
        assert reqs[p]['finish_reason']=='length' and reqs[p]['max_tokens']==1
    q=reqs[rid]
    ids=q['token_ids']
    assert response[rid]['response_sha']==sha256(q['text'].encode()).hexdigest()
    assert response[rid]['tokens']==len(ids) and response[rid]['finish']==q['finish_reason']
    assert q['max_tokens']==resume['limit']==seg['limit']-seg['first_tokens']
    t=tok.decode(ids,skip_special_tokens=True)
    tail=q['text']!=t
    if tail: assert q['text']+chr(65533)==t
    j=ids.index(CLOSE) if CLOSE in ids else len(ids)
    s=tok.decode(ids[:j],skip_special_tokens=True).replace('<think>','').strip()
    after=tok.decode(ids[j+1:],skip_special_tokens=True).strip()
    assert ids.count(CLOSE)<=1 and ids.count(OPEN)<=1
    assert (q['finish_reason']=='length')==(len(ids)==q['max_tokens'])
    assert bool(s)
    assert (q['finish_reason']=='stop')==(ids[-1]==248044)
    assert seg['state']==('no_unique_close' if OPEN in ids or CLOSE not in ids else
                           'truncated' if q['finish_reason']!='stop' else 'closed')
    if seg['state']=='closed':
        assert after and q['text'].count('</think>')==1
        assert after==q['text'].split('</think>')[-1].strip()
        assert not tail
        assert seg['answer_tokens']==len(ids)-j-1 and seg['thought_tokens']==j
    plain=re.sub(r'<zoom>\s*[A-IX]?\s*</zoom>|</?zoom>|</?think>','',s,flags=re.I).strip()
    zoom_count=len(re.findall(r'<zoom>\s*[A-IX]\s*</zoom>',s))
    latin=len(re.findall(r'[a-zA-Z]{2,}',plain))
    han=len(re.findall(r'[\u3400-\u9fff]',plain))
    lang=('mixed' if latin>=5 and han>=6 else 'en' if latin>=5 else 'zh' if han>=4 else 'symbols')
    norm=re.sub(r'\s+','',plain.lower())
    # Adjacent 3x repeat of at least six chars, with at least three distinct substantive chars.
    repeat=any(len(set(re.sub(r'[^a-z0-9\u3400-\u9fff]','',m[1])))>=3
               for m in re.finditer(r'(?=(.{6,60}?)\1\1)',norm))
    # A second, less strict signal for scattered repeated phrasing, not a loop diagnosis.
    spans=Counter(norm[i:i+16] for i in range(len(norm)-15))
    recurring=any(cnt>=3 and len(set(re.sub(r'[^a-z0-9\u3400-\u9fff]','',key)))>=5 for key,cnt in spans.items())
    last=plain[-72:].lower()
    if re.search(r'(?:[+×=/−*-]|\\frac\{|\\times|\d+\s*[+×=/−*-])\s*$',last):end='op'
    elif re.search(r'(?:maybe|perhaps|alternatively|possibly|可能|或者|假如|也许|难道|是不是|会不会|猜测|比如)',last):end='maybe'
    elif re.search(r'[?？][\s\x22”]*$',last):end='q'
    elif re.search(r'(?:therefore|hence|finally|the answer|所以|因此|答案|谜底|应该是)',last):end='result'
    elif re.search(r'[,，、：:;；]$',last):end='comma'
    else:end='none'
    decision=ev(row,'native_decision')
    state=seg['state']
    assert bool(decision)==(state=='closed')
    d=decision[0]['decision'] if decision else ''
    assert d in ('','no_executable_support','confirmed','keep_verified','selected','invalid','new_proposal','no_consensus','supports_second','only_valid')
    imidx=ids.index(248046) if 248046 in ids else -1
    overrun=(imidx>=0 and bool(tok.decode(ids[imidx+1:],skip_special_tokens=True).strip()))
    if re.search(r'(?:\d\s*[-+×=*/]\s*\d|\\frac|\\times|\b\d+(?:\.\d+)?\s*(?:cm|mm|kg|m)\b)',last):tail_type='calculation'
    elif re.search('image|picture|left|right|above|below|center|图中|图片|位置|左侧|右侧',last):tail_type='image'
    elif re.search('汉字|部首|字形|笔画|拼音|谐音|读音|同音',last):tail_type='glyph'
    elif re.search('意思|含义|双关|谜面|字面|象征|解释',last):tail_type='meaning'
    else:tail_type=''
    zoom_codes=re.findall(r'<zoom>\s*([A-IX])\s*</zoom>',s)
    same_zoom=max(Counter(zoom_codes).values(),default=0)
    assert len(zoom_codes)==zoom_count
    assert len(ev(row,'native_action'))==int(kind!='riddle')
    assert seg['forwarded']==(kind!='riddle')
    return dict(same_zoom=same_zoom,imlast=imidx==len(ids)-1,tail_type=tail_type,nchar=len(plain),han=han,latin=latin,overrun=overrun,zoom_count=zoom_count,k=kind,s=state,stop=q['finish_reason']=='stop',opened=OPEN in ids,closed=CLOSE in ids,
                body=bool(after),lang=lang,topics=categories(kind,plain),repeat=repeat,recurring=recurring,
                end=end,im=248046 in ids,tail=tail,n=len(ids),limit=q['max_tokens'],decision=d,
                reopen_mid=OPEN in ids and ids.index(OPEN)>0,tag=bool(re.search(r'</?zoom>',s)),zcount=s.count('<zoom>'),
                central=seg.get('action')=='E')
out={}
for kind in ('math','picture','riddle'):
    for uid,x,y in pairs(kind):
        replies=[]
        for run,row in [('a',x),('b',y)]:
            for seg in ev(row,'native_segment'):
                assert run not in out.get(uid,{})
                out.setdefault(uid,{})[run]=metrics(kind,seg,row)
                replies.append(next(q['token_ids'] for q in row['requests'] if q.get('request_id')==seg['continuation']))
        if len(replies)==2:
            for result in out[uid].values():
                result['same_pair']=(replies[0]==replies[1])
assert sum(map(len,out.values()))==180
import base64,zlib
print(base64.b64encode(zlib.compress(json.dumps(out,separators=(',',':')).encode())).decode())
