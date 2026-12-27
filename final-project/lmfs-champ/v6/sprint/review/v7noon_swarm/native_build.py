"""Build anonymous, per-attempt remarks from non-textual metrics; verify against the public atlas shape."""
from pathlib import Path
import base64, collections, gzip, json, re, sys, zlib

root=Path(__file__).resolve().parent
scan=json.loads(zlib.decompress(base64.b64decode(sys.stdin.read().strip(),validate=True)))
C=collections.Counter
all_rows=[r for entries in scan.values() for r in entries.values()]
assert len(all_rows)==180 and len(scan)==92
assert all(re.fullmatch('[0-9a-f]{12}',u) and set(d)<=set('ab') for u,d in scan.items())
seen=set()
with gzip.open(root/'../../final7/atlas3.jsonl.gz','rt',encoding='utf8') as f:
    for raw in f:
        event=json.loads(raw)
        if event['run'] not in ('z7ymbpick_a','z7ymbpick_b'):continue
        for e in event['events']:
            if e['event']!='native_segment':continue
            uid,key=event['id'],event['run'][-1]
            assert (uid,key) not in seen
            seen.add((uid,key))
            m=scan[uid][key]
            assert m['k']==event['kind'] and m['s']==e['state']
            assert m['limit']==e['limit']-e['first_tokens']
assert len(seen)==180
topics=dict(code='程序词',angle='角度',grid='网格或路径',size='尺寸量',ratio='比例',calc='算式',num='数字',
            visual='图像描述',sound='字音',glyph='字形字符',space='方位',idiom='成语俗语',name='名称',
            color='颜色',zoom='区域放大',object='形状物件',language='语言释义',word='字面含义',
            poss='假设猜测',riddle='题意或谜底')
lang=dict(mixed='中英混写',en='英文词',zh='中文',symbols='短词或符号')
gate=dict(confirmed='与原候选一致',new_proposal='新增候选，仍需复核',no_consensus='与两条短答均不一致',
          selected='有程序支持，门控改选',no_executable_support='缺程序支持，未改选',
          keep_verified='有程序支持，保留原选',invalid='格式未过门控',supports_second='支持备选',only_valid='作为唯一有效候选')
def describe(x):
    tags='、'.join(topics[t] for t in x['topics'])
    label=lang[x['lang']]
    if tags:label+='，涉及'+tags
    elif x['nchar']<=15:label+='，去标签仅余短片段'
    else:label+='，内容类型不明'
    parts=[label]
    if x['zoom_count']>=3:
        parts.append('复写选区标签'+str(x['zoom_count'])+'次')
    elif x['tag']:
        parts.append('续段又写选区标签')
    if x['repeat']:parts.append('正文相邻串三连复写')
    elif x['recurring']:parts.append('正文有反复长串')
    if x['opened']:parts.append('段中重开' if x['reopen_mid'] else '开头重复起标')
    if x['s']=='closed':
        parts.append('闭合，'+gate[x['decision']])
    elif x['closed']:
        if x['opened']:parts.append('虽有闭标，重开使格式无效')
        if not x['stop']:parts.append('闭标后触顶，末答未获接纳')
    elif x['stop']:
        parts.append('遇终止符，未闭合')
    else:
        detail=dict(op='末尾停在运算符附近',maybe='末段仍有推测语',q='末尾仍是问句',
                    result='已有结论提示词',comma='末尾停在分隔符').get(x['end'])
        if not detail:detail=dict(calculation='末段仍有算式或单位',image='末段仍提图像方位',
                     glyph='末段仍提字形或字音',meaning='末段仍在谈词义').get(x['tail_type'])
        if x['tail']:detail='末端字符解码不全'
        if detail:parts.append(detail)
        parts.append(str(x['limit'])+' token 触顶，未闭合')
    return '；'.join(parts)+'。'
items={k:{tag:describe(x) for tag,x in v.items()} for k,v in sorted(scan.items())}
assert all(0<len(s)<130 and not any(w in s for w in ('<','>','{','}')) for v in items.values() for s in v.values())
(root/'native.json').write_text(json.dumps(items,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print('verified',len(items),len(seen),sum(s['s']=='closed' for s in all_rows))
for name,fields in [('im',('k','s','im','imlast','overrun','tail')),('state',('k','s','opened','closed','body')),('lang',('k','lang'))]:
    print(name,C(tuple(s[k] for k in fields)for s in all_rows))
print('zoom',C((s['k'],s['s'],s['same_zoom']>=3,s['zoom_count']>=3,s['tag'])for s in all_rows))
print('same',C((c['k'],c.get('same_pair')) for a in scan.values() for c in [next(iter(a.values()))]))
print('size',max(s['zoom_count'] for s in all_rows),max(s['same_zoom'] for s in all_rows))
print('repeat',C((s['k'],s['repeat'],s['recurring']) for s in all_rows))
print('decisions',C((s['k'],s['decision']) for s in all_rows))
print('individuals',C((s['k'],s['closed'],s['nchar']<=15,s['stop']) for s in all_rows))
