from base import *
def brain():
 r=random.Random(5200)
 names='松竹梅兰菊荷柳枫桃梨桂杏榆槐茶柏'
 for i in range(70):
    a,b,c,d=r.sample(names,4)
    # test truth tables for one true speaker
    people=[a,b,c,d]
    while True:
        claims=[(r.choice(people),r.randint(0,1)) for _ in people]
        if len(set(claims))<4:continue
        k=r.choice([1,2,3])
        ans=[z for z in people if sum((z==x)==t for x,t in claims)==k]
        if len(ans)==1 and len(set(x for x,t in claims))>=3:break
    text='；'.join(f'{p}说“'+('是' if t else '不是')+x+'”' for p,(x,t) in zip(people,claims))
    yield 'truth',f'{a}{b}{c}{d}四人中只有一人藏了印章。{text}。恰有{k}人说真话，谁藏了印章？只答代号。',ans[0]
    # circular ordering, following direction
    s=r.sample(names,r.randint(5,9));k=r.randint(2,min(6,len(s)))
    chain=list(zip(s,s[1:]+s[:1]));r.shuffle(chain);chain.pop()
    clues='，'.join(x+'在'+y+'的逆时针紧邻位置' for x,y in chain)
    yield 'circle',f'圆桌坐着{len(s)}人，{clues}。从{s[0]}起顺时针数，自己算第一个，第{k}个是谁？',s[k-1]
    n=r.randint(4,15);m=r.randint(2,9);z=r.randint(1,m-1)
    sec=(n-1)*m; extra=r.randint(1,6)
    yield 'clock',f'老钟每两响间隔相同。第一响到第{n}响用{sec}秒。从第一响起计时，过了{sec+m*extra+z}秒，已听见几响？只写数字。',str(n+extra)
    h=r.randint(7,15);u=r.randint(3,6);v=r.randint(1,u-1)
    yield 'snail',f'一只蜗牛从{h}米深的井底往上爬，白天爬{u}米，没出井就会在夜里滑下{v}米。第几天第一次见到井口外的草地？只答天数。',str(1+math.ceil((h-u)/(u-v)))
    n=r.randint(6,24);j=r.randint(2,n-2);k=r.randint(1,j-1)
    yield 'race',f'{n}人长跑，没人被套圈。小鹿原排第{j}，先超过前面紧挨的{k}人，又被身后一人超过。此时小鹿排第几？用数字。',str(j-k+1)
    x,y,z=r.sample(range(2,18),3)
    yield 'socks',f'黑暗中从混放的{x}只白袜、{y}只黑袜和{z}只灰袜中取袜，不分左右脚。要保证三种颜色各至少凑出一双，最少取几只？只写数字。',str(x+y+z-min(x,y,z)+2)
    n=r.randint(6,20);k=r.randint(2,min(6,len(s)))
    yield 'fence',f'一根绳拉直后每隔{k}米做个记号，连两端共有{n}个记号。再把两端重合系成圈，绳长不变。沿圈每隔{k}米插一面旗，接头也插，一共几面？只答数字。',str(n-1)
    s=r.sample(names,5);a,b,c,d,e=s
    person,rel=r.choice([(a,'姑姑'),(d,'爷爷'),(b,'伯伯')])
    yield 'family' ,f'{a}是{b}的亲姐姐，{c}是{b}的亲弟弟，三人同父同母，且{b}是男孩。{d}是{a}的父亲，{e}是{c}的女儿。{e}该叫{person}什么？用普通话两字称谓。',rel
    n=r.randint(4,14);m=r.randint(3,11);j=r.randint(1,m-1)
    yield 'book',f'小书虫从一本书第{2*n}页的正中央向后垂直钻到第{2*(n+m)-1}页的正中央。奇数页在纸叶正面，偶数页在背面。完整钻穿了几张纸叶？只填数字。',str(m-1)
    s=r.sample(names,4);a,b,c,d=s
    metal=r.choice('金银铜铁')
    yield 'cups' ,f'四个杯子标着{a}{b}{c}{d}，杯底依次压着金、银、铜、铁四枚牌。先互换{a}和{c}下的牌，再把{c}、{b}、{d}下的牌按此顺序循环移到下一杯下。{metal}牌在哪个杯下？',dict(zip('金银铜铁',[b,d,a,c]))[metal]

