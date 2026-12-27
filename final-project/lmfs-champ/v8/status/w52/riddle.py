from base import *
from lex import lex
from brain import brain
def norm(q):
 q=unicodedata.normalize('NFKC',q).casefold().removeprefix('[riddle]')
 q=re.sub(r'只输出最简答案。?|只答答案。?|只输出答案。?','',q)
 if '——' in q and '歇后语' in q:q=q.split('——')[0].replace('补全歇后语','')
 return ''.join(z for z in q if z.isalnum())
def sources():
 for x in refs('riddle'):yield 'train',x['family'],x['input']['prompt'][9:],x['final']
 for x in rows(Path('data_v9_gpt_cot/v9_gpt_riddle_cot.jsonl')):yield 'gpt',x['meta']['family'],x['prompt'][9:],x['target']
 w=Path('status/w18_night/riddle.jsonl')
 assert sha(w.read_bytes())=='b108ad752fe208c080af47e0bf207a549e736ae679f3111836f4ed324cd8d7a0'
 reviewed=set(map(int,'''3 40 55 56 57 58 59 61 62 63 64 65 66 67 68 69 73 74 79 82 84 86 91 99 113 114 117 118 141 144 214 215 217 218 219 220 221 225 227 229 237 277 281 282 284 350 351 357 363 365 367 368 369 370 371 373 396 399 400 441 520 521 524 573 578 589 591 592 593 596 623 624 626 627 628 629 630 631 670 675 1324 1325 1331 1336 1349 1352 1366 1367 1368 1369 1370 1371 1372 1377 1380 1393 1396 1397 1398 1414 1430 1431 1435 1436 1437 1629 1709 1794 1797 1823 1826 1827 2004 2007 2010 2079'''.split()))
 rules={'休':'人木','林':'木木','旦':'日一','闪':'门人','岩':'山石','好':'女子','秋':'禾火','明':'日月','相':'木目','苗':'田草','仙':'人山','闲':'门木','吕':'口口','从':'人人','杳':'木日','尖':'小大','男':'田力','思':'田心','尘':'小土','泉':'白水','歪':'不正','泪':'水目','信':'人言','闷':'门心','看':'手目','晶':'三日','妈':'女马','家':'豕宀','合':'一人口'}
 for i,x in enumerate(rows(w)):
    q=x['prompt'].splitlines()[1];a=x['target']
    if i not in reviewed:
        if not re.search('倚木|依木|人靠一木|人立木旁|禾旁有火|火烧禾苗|禾火|禾苗旁边一把火|田上长草|草下藏着一口田|田上草帽|山下石|石上有山|山石相依|山下有“石”|日月同辉|日出一线，升|门里有人|门里一个人|门字框内|左边是女|女字旁边子|白水映|目在水中|木下落日|三日聚|双人并立|木旁有目',q):continue
        if a not in rules or not ('字' in q and Counter(rules[a])<=Counter(q)) or re.search('编号|谐音|[0-9]|加一笔',q):continue
    if a not in q:yield 'w18','reviewed' if i in reviewed else 'components',q,a
 for line in Path('status/w52/classic.txt').read_text(encoding='utf-8-sig').splitlines():
    q,a=line.split()
    if q.startswith(('壶里','老虎拉','钉头','唐僧','玻璃','歪嘴','懒婆','和尚的','门缝','八月','井底','大海','老牛','仇人','三天','塞翁','船到','有借','三十六')):continue
    yield 'new','hou',f'补全歇后语：{q}——（{len(a)}个字）',a
 for f,q,a in itertools.chain(lex(),brain()):yield 'new',f,q,a
if __name__=='__main__':
 groups=defaultdict(list);bad=Counter()
 for src,f,q,a in sources():
    p=pp.build_riddle_prompt(q.strip())
    if src=='new' and f in {'swap','undo','link'} and a in p:continue
    if not a.strip() or '\n' in a or len(a)>16 or not safe('riddle',p,a):bad[src]+=1;continue
    groups[norm(p)].append(row('riddle',f,p,a,source=src))
 l=[g[0] for k,g in groups.items() if k and len({x['target'] for x in g})==1]
 print('conflicts',sum(len({x['target'] for x in g})>1 for g in groups.values()),bad)
 print('new',Counter(x['meta']['family'] for x in l if x['meta']['source']=='new'))
 for x in l:
    if x['meta']['family']=='components':print(x['prompt'][9:],x['target'])
 assert len(l)>=3500 and sum(x['meta']['source']=='new' for x in l)>=1500
 export('riddle_4k',l)
