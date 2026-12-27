"""Read via remote_review. Count literal signals in the student's observable native text.
No free text or open-ended fields in output. A rejected but explicitly delimited suffix,
when present, is checked only to assess the scope of a parser-only change."""
import os, zipfile, unicodedata
from decimal import Decimal
os.environ.update(TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1')
sys.path.insert(0,str(Path('../../.venv-vllm/lib/python3.12/site-packages').resolve()))
from tokenizers import Tokenizer
folder=Path('mb/model')
tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
digest=sha256(json.dumps({p.name:sha256(p.read_bytes()).hexdigest()for p in folder.iterdir()if 'tokenizer'in p.name},sort_keys=True).encode()).hexdigest()
assert all(json.loads((Path(t)/'report.json').read_bytes())['metadata']['tokenizer_hash']==digest for t in runs)
OPEN,CLOSE=248068,248069
signals={
 '几何角度':r'\b(?:angles?|degrees?|parallel|perpendicular)\b|°|角度|垂直|平行',
 '面积体积':r'\b(?:area|surface|volume|perimeter)\b|面积|周长|体积',
 '尺度单位':r'\b(?:length|height|width|radius|diameter|units?|cm|meters?)\b|长度|宽度|单位',
 '距离步数':r'\b(?:steps?|distance|shortest|moves?|jump)\b|距离|最短|步数',
 '格阵坐标':r'\b(?:coordinate|row|column|grid|matrix|cells?|rows?|columns?)\b|坐标|网格|矩阵',
 '连通路径':r'\b(?:paths?|reach|adjacent|neighbors?|neighbours?|blocked)\b|连通|邻接|路径',
 '旋转翻折':r'\b(?:mirror|flip|fold|rotate|rotation|rotated|reflection|folded|opposite)\b|旋转|折叠|翻转|对面',
 '方程关系':r'\b(?:solve|equations?|substitute|algebra|system of|inequality)\b|方程|代入|等式',
 '比例分数':r'\b(?:ratios?|percentage|fraction|similar|proportion)\b|比例|百分|相似|分数|\\frac',
 '求和计数':r'\b(?:sum|add|count|total|number of|how many)\b|共有|总数|相加|合计|求和',
 '界限比较':r'\b(?:least|most|maximum|minimum|greater|less than|larger|fewer|more than)\b|至少|至多|最多|最少|大小关系|大于|小于',
 '事件顺序':r'先后|第一|第二|第三|名次|依次|顺序|超过|接着|排列|从前|次序|排在',
 '时间间隔':r'时间|时针|分钟|次数|周期|小时|间隔|年龄',
 '字数格式':r'字数|[一二三四五六七八九十两0-9]个?字|格式|字母|标点|首字',
 '字形部件':r'偏旁|部首|笔画|形状|汉字|拆字|字形|结构|拆开|文字|\b(?:characters?|shapes?|letters?|radicals?)\b',
 '语音双关':r'谐音|读音|同音|双关|发音|拼音|\b(?:puns?|pinyin|homophones?|pronounced)\b',
 '人物姓名':r'人物|角色|姓名|名字|人名|\b(?:person|name|people|man|woman)\b',
 '位置方向':r'左[右边侧上下]|右[边侧上下]|[上下][方边面]|中间|朝向|方向|相反|位置|\b(?:left|right|direction|above|below|center|middle|bottom|top)\b',
 '颜色':r'颜色|红色|蓝色|黑色|白色|黄色|绿色|\b(?:colou?rs?|red|black|blue|white|yellow|green)\b',
 '成语俗语':r'成语|俗语|歇后语|惯用语|\b(?:idioms?|proverbs?)\b',
 '图像局部':r'细节|局部|放大|裁剪|选区|\b(?:zoom|region|crop|enlarged|detail)\b',
 '推测备选':r'也许|可能|或许|猜测|或者|假设|\b(?:maybe|perhaps|possibly|might|alternatively|assume|could be)\b',
 '回查修正':r'重新|检查|验证|不对|再看|仔细|然而|换个|\b(?:check|verify|rethink|wait|however|actually|recalculate|instead)\b',
 '算式':r'(?<![a-z])\d\s*[-=*/×+−]\s*(?:\d|[a-z])|\\times|\\div|\\sqrt|求解|加上|减去|除以|乘以',
 '总结用语':r'所以|因此|综上|得出|最后|故而|\b(?:thus|hence|therefore|conclusion|finally|in summary)\b',
}
def observed(txt):
    found=[]
    for order,(label,rx) in enumerate(signals.items()):
        hit=re.search(rx,txt,re.I)
        if hit:found.append((hit.start(),order,label))
    return [lab for _,_,lab in sorted(found)[:7]]
def capture():
    out={};probe={}
    for k in ('math','picture','riddle'):
        for i,x,y in pairs(k):
            for s,r in zip('ab',(x,y)):
                for seg in ev(r,'native_segment'):
                    resp=next(t for t in r['requests']if t.get('request_id')==seg['continuation'])
                    ids=resp['token_ids'];j=ids.index(CLOSE) if CLOSE in ids else len(ids)
                    front=tok.decode(ids[:j],skip_special_tokens=True)
                    front=re.sub(r'<zoom>[^<>]*</zoom>|</?think>',' ',front).strip()
                    q=dict(cues=observed(front),restart=ids.count(OPEN),close=ids.count(CLOSE),end=resp['finish_reason'])
                    if CLOSE in ids and seg['state']!='closed':
                        suffix=tok.decode(ids[j+1:],skip_special_tokens=True).strip()
                        assert k!='riddle' and ids.count(CLOSE)==1 and suffix
                        probe[i,s]=(r,k,suffix)
                    out.setdefault(i,{})[s]=q
    return out,probe
def matches(k,ref,x):
    if k=='math':
        x=x.replace('−','-').replace(',','').strip()
        x=re.sub(r'^答案[：:]\s*','',x).strip()
        return bool(re.fullmatch(r'[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)',x)) and Decimal(x)==Decimal(re.fullmatch(r'直接作答：([^\n]+)\n求助单选：([A-D])',ref)[1])
    def norm(s):
        s=unicodedata.normalize('NFKC',s).casefold().strip()
        return ''.join(c for j,c in enumerate(s) if c in '-+−'or(c=='.'and j+1<len(s)and s[j+1].isdigit()) or not(c.isspace()or unicodedata.category(c).startswith('P')))
    forms=[t for line in ref.splitlines()for t in re.sub(r'^\s*(?:其他可接受写法|可接受答案|acceptable answers)\s*[:：]\s*','',line,flags=re.I).split('/')]
    return norm(x) in {norm(t) for t in forms if norm(t)}
out,probe=capture()
assert len(out)==92 and sum(map(len,out.values()))==180 and len(probe)==9
raw=Path('../../contracts/split_manifest.json').read_bytes()
assert sha256(raw).hexdigest()=='166a7f93067eeb0ea26083f75edfd08020ca42cde0a1a1ed11551153ba275d2d'
meta=json.loads(raw)
with zipfile.ZipFile('../gen2_dev_only.zip') as z:
    for (i,s),(r,k,suffix) in probe.items():
        _,b,j=r['id'].split('-')
        assert b in meta['splits']['dev']
        buf=z.read(f'dev/{b}/cards.json')
        assert sha256(buf).hexdigest()==meta['bank_sha256'][b]
        card=json.loads(buf)[int(j)-1]
        assert card['kind']==k
        ref=card['reference'].strip()
        assert matches(k,ref,r['final'])==(r['final_grade']=='correct')
        out[i][s]['rejected_suffix_match']=matches(k,ref,suffix)
print(json.dumps(out,ensure_ascii=True))
