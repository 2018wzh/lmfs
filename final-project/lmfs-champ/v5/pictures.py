"""Authored idiom puzzles. Every image has four shuffled glyphs or a visual substitution."""
from pool import *
from PIL import Image,ImageDraw,ImageFont
gate=Gate(HERE/'pictures')
rng=random.Random(453299)
font='C:/Windows/Fonts/msyhbd.ttc'
words="""凿壁偷光 破釜沉舟 拔苗助长 杯弓蛇影 闻鸡起舞 悬梁刺股 画龙点睛 守株待兔 叶公好龙 亡羊补牢 纸上谈兵 掩耳盗铃 自相矛盾 一鸣惊人 一箭双雕 天衣无缝 水滴石穿 口是心非 鱼目混珠 刻舟求剑 望梅止渴 画蛇添足 三顾茅庐 八仙过海 卧薪尝胆 胸有成竹 愚公移山 负荆请罪 狐假虎威 雪中送炭 锦上添花 邯郸学步 井底之蛙 盲人摸象 对牛弹琴 四面楚歌 东施效颦 南辕北辙 指鹿为马 按图索骥 走马观花 狼吞虎咽 跋山涉水 如鱼得水 虎头蛇尾 鹤立鸡群 闭门造车 抛砖引玉 打草惊蛇 乘风破浪 铁杵成针 兔死狐悲 胆小如鼠 心猿意马 守口如瓶 鸟语花香 破镜重圆 入木三分 才高八斗 五光十色 夸父逐日 精卫填海 女娲补天 嫦娥奔月 乘人之危 横刀夺爱 调虎离山 风吹草动 引狼入室 一叶知秋 鸡犬不宁 柳暗花明 首鼠两端 金蝉脱壳 悬崖勒马 唇亡齿寒 炉火纯青 马到成功 门可罗雀 满城风雨 鬼斧神工 顺手牵羊 覆水难收 兵临城下 借刀杀人 滥竽充数 百里挑一 眉飞色舞 老马识途 一鼓作气 闭月羞花 九死一生 鸡飞蛋打 四海为家 花好月圆 危如累卵 渔翁得利 张灯结彩 竹篮打水 草木皆兵 水深火热 车水马龙 寸步难行 手舞足蹈 秋高气爽 青梅竹马 翻山越岭 杯水车薪 眼高手低 火中取栗 全军覆没 出口成章 天马行空 明修栈道 暗度陈仓 守望相助 如虎添翼 一筹莫展 远走高飞 刮目相看 鹤发童颜 披星戴月 天南地北 煮豆燃萁 坚如磐石 刀山火海 聚沙成塔 千军万马 单刀赴会 抱薪救火 别出心裁 过河拆桥 五体投地 百花齐放 东山再起 光阴似箭 倾国倾城 黄粱一梦 九牛一毛 夜郎自大 围魏救赵 以卵击石 一丝不苟 风和日丽 双管齐下 风雨同舟 青出于蓝 滴水不漏 十指连心 左右逢源 口若悬河 一帆风顺 见风使舵 鱼跃龙门 神机妙算 老当益壮 虎口脱险 山清水秀 卷土重来 烂熟于心 振聋发聩 日月如梭 海底捞针 云开雾散 大海捞针 临渊羡鱼 画饼充饥 独木难支 金榜题名 雄心壮志 一马当先 争分夺秒 叱咤风云 两袖清风 无中生有 居安思危 迎刃而解 直捣黄龙 乐不思蜀 三心二意 有口难言 乘虚而入 狡兔三窟 高山流水 功亏一篑 十全十美 安步当车 众星捧月 老牛舐犊 骑虎难下 勤能补拙 水落石出 一针见血 孤掌难鸣 栩栩如生 鸦雀无声 班门弄斧 轻描淡写 囊萤映雪 小鸟依人 名落孙山 沉鱼落雁 天崩地裂 两全其美 讳疾忌医 望洋兴叹 螳臂当车 投鼠忌器 坐井观天 开卷有益 夜以继日 狼狈为奸 宾至如归 高枕无忧 花言巧语 事半功倍 得不偿失 木已成舟 辗转反侧 三人成虎 走投无路 捷足先登 独占鳌头 因小失大 惊弓之鸟 无懈可击 一见如故 飞蛾扑火 和风细雨 笨鸟先飞 腾云驾雾 独树一帜 力挽狂澜 鹤唳风声 蛛丝马迹 隔岸观火 山穷水尽 欢天喜地 石破天惊 同舟共济 拾金不昧 人山人海 金玉满堂 只手遮天 自食其果 星罗棋布 拨云见日 物极必反 人声鼎沸 百发百中 路不拾遗 门庭若市 明珠暗投 三足鼎立 事与愿违 目瞪口呆 风驰电掣 风起云涌 望眼欲穿 斗转星移 地动山摇 迫在眉睫 信口开河 左顾右盼 头重脚轻 惊涛骇浪 如梦初醒 七嘴八舌 咬牙切齿 争先恐后 一举两得 出生入死 风餐露宿 博古通今 鸡毛蒜皮 人才济济 形影不离 自投罗网 近水楼台 水到渠成 摩拳擦掌 鹤立鸡群 眼疾手快 七零八落 闲云野鹤 举一反三 草船借箭 守正出奇 踏破铁鞋 大器晚成 雨后春笋 眼花缭乱 能言善辩 杞人忧天 腾蛟起凤 管中窥豹 闭目养神 九霄云外 百步穿杨 见多识广 心花怒放 耳目一新 水泄不通 名副其实 一败涂地 机不可失 视而不见 明察秋毫 狼子野心 招兵买马""".split()
old={r['target'] for r in load(ROOT/'datasets/v4_raw/v4_picture_rebus.jsonl')}
bad={'鹤唳风声','竹篮打水','踏破铁鞋','近水楼台'}
subs=dict(zip('一二三四五六七八九十百千万',list('123456789')+['10','100','1000','1万']))
subs.update({'日':'☀','月':'☾','心':'♥','星':'★','花':'✿','雨':'☂','雪':'❄','上':'↑','下':'↓','左':'←','右':'→','金':'Au','水':'H₂O','火':'🔥','山':'⛰'})
for key in ['火','山','花','雨','雪','月','日','心','星','水']:subs.pop(key)
for i,a in enumerate(sorted(set(words)-old-bad)):
    if len(a)!=4 or a in gate.ex['picture_answers']:continue
    im=Image.new('RGB',(680,380),rng.choice(['#fff6df','#f6f9ff','#ebf7f4']))
    d=ImageDraw.Draw(im)
    chars=list(a)
    if any(c in subs for c in chars):
        tokens=[subs.get(c,c) for c in chars]
        coords=[(115+150*k,190) for k in range(4)]
        q='图中符号或数字替代了部分汉字。还原一个四字成语，只写答案。'
        cat='symbol'
    else:
        rng.shuffle(chars)
        while sum(c==a[k] for k,c in enumerate(chars))>1:rng.shuffle(chars)
        tokens=chars
        coords=[(160,98),(515,98),(160,275),(515,275)] if i%2 else [(106+155*k,rng.randrange(110,270)) for k in range(4)]
        q='图中四个散落的字可以重排成哪个成语？仅写四字。'
        cat='anagram'
    for j,((x,y),token) in enumerate(zip(coords,tokens)):
        col=rng.choice(['#b83424','#104b88','#143f37','#452980'])
        radius=67
        d.rounded_rectangle((x-radius,y-radius,x+radius,y+radius),18,fill='white',outline=col,width=3)
        d.text((x,y-5),token,fill=col,anchor='mm',font=ImageFont.truetype(font,76 if len(token)==1 else int(145/len(token))))
    path=f'images/rebus/r{i:05d}.png'
    (gate.out/path).parent.mkdir(parents=True,exist_ok=True)
    im.save(gate.out/path)
    gate.add(row('picture','idiom:'+a,pp.build_picture_prompt(q),a,path,source='v5_original',subtype=cat))
gate.save()
