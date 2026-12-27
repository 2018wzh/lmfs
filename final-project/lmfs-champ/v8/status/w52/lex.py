from base import *
sys.path.insert(0,str(Path(__file__).parent/'deps'))
from pypinyin import pinyin,Style
import jieba
from functools import lru_cache
r=random.Random(523)
parts={};left=defaultdict(list);right=defaultdict(list)
for line in Path('status/w52/parts.txt').read_text(encoding='utf-8-sig').splitlines():
 l,*words=line.split()
 for a,b in words:
    if b=='错' or a in '满锁碰汤杨扬场足' or l=='足' or a in parts:continue
    parts[a]=(l,b);left[l].append(a);right[b].append(a)
data=[s.decode().split() for s in jieba.get_dict_file()]
freq={w:int(v) for w,v,t in data if len(w)==1}
words=sorted([(int(v),w) for w,v,t in data if len(w)==2 and t in 'an vn a d ad b j l n v'.split() and int(v)>=10 and len(set(w))==2],reverse=True)
idioms=[w for v,w in sorted([(int(v),w) for w,v,t in data if len(w)==4 and t=='i' and len(set(w))>=3 and int(v)>=6],reverse=True)]
@lru_cache(None)
def py(a):
 z=pinyin(a,style=Style.TONE3,heteronym=True,strict=True)[0]
 return z[0] if len(z)==1 and z[0][-1:].isdigit() else None
sounds=defaultdict(list)
for c in sorted(freq,key=freq.get,reverse=True):
 if freq[c]>=500 and py(c) and c not in '囬妳祂祢牠':sounds[py(c)].append(c)
def lex():
 pool=defaultdict(list)
 def send(f,q,a):pool[f].append((f,q,a))
 for v,w in words:
    if not all(c in parts for c in w):continue
    clues=[]
    for c in w:
        l,b=parts[c];d=[x for x in left[l] if x not in w];e=[x for x in right[b] if x not in w]
        if not d:break
        x=r.choice(d)
        clues.append(r.choice([f'取「{x}」左半，右配「{b}」',f'「{x}」留左边，右边改作「{b}」']) if not e else f'「{x}」的左旁和「{r.choice(e)}」的右部')
    if len(clues)==2:
        send('graft',r.choice(['拆字猜双字词。','两字灯谜，偏旁按左右拼合。','把两个字依次拼好，猜一词。'])+'前字'+clues[0]+'，后字'+clues[1]+'。',w)
 for a,(l,b) in parts.items():
    d=[x for x in left[l] if x!=a];e=[x for x in right[b] if x!=a]
    if len(d)<2 or not e:continue
    x,y=r.sample(d,2);z=r.choice(e)
    send('swap',r.choice([f'「{z}」脱下左衣，换上「{x}」的左半边，变成哪个字？',f'和「{x}」「{y}」共有左旁，又同「{z}」共用右半。打一字。',f'「{x}」只留左半，「{z}」只留右半，二者不换位。合成什么字？']),a)
    send('undo',f'先把「{x}」的右部换成「{z}」的右部，再从新字中去掉「{y}」的左旁。最后剩下的右部是什么？',b)
 idi=defaultdict(set)
 for w in idioms:
    for i,c in enumerate(w):
        if w.count(c)==1:idi[w[:i]+'□'+w[i+1:]].add(c)
 by=defaultdict(list)
 for q,s in idi.items():
    if len(s)==1:by[next(iter(s))].append(q)
 for a,L in by.items():
    if len(L)<2:continue
    x=L[0];y=next((z for z in L[1:] if z.index('□')!=x.index('□') and len(set(z)&set(x))==1),None)
    if y:send('link',r.choice([f'一字串两词：「{x}」「{y}」的空格须填同一字。是哪个字？',f'灯谜会挂了两张残签：{x}、{y}。同一个字从两张签上掉了下来，猜这个字。',f'「{x}」和「{y}」各缺一个相同的汉字，补哪个字才都通顺？']),a)
 for w in idioms:
    cand=[(i,[c for c in sounds.get(py(a),[])[:12] if c not in w]) for i,a in enumerate(w)]
    cand=[z for z in cand if z[1]]
    if len(cand)<2 or w in '土耳其人 安史之乱 打狗棒法 九阴真经 玉女心经':continue
    chars=list(w)
    for i,L in r.sample(cand,2):chars[i]=r.choice(L)
    q=''.join(chars)
    send('sound',r.choice([f'听音猜四字熟语：「{q}」。其中两个字只借了同音，写出原词。',f'「{q}」是故意把两个字写成同音字的灯谜。还原这个四字词。',f'小徒弟听写时错了两个同音字，交上来「{q}」。原来的四字熟语是什么？']),w)
 for f,n in dict(graft=610,swap=330,undo=90,link=410,sound=570).items():
    ls=pool[f]
    print(f,len(ls),ls[:2],flush=True)
    yield from ls[:n]
if __name__=='__main__':print(len(list(lex())))
