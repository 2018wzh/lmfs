"""Generate and validate anonymous ARC observations from the remote aggregate and local atlas."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from collections import Counter
from remote_review import read_only

HERE = Path(__file__).resolve().parent
FINAL = HERE.parents[1] / "final7"
TAGS = ("z7ymbpick_a", "z7ymbpick_b")
OPS = ("旋90", "左右镜像", "旋180", "转置", "旋270", "上下镜像", "反对角反射", "原向")
FEATURES = {
    "zip":"并列取值", "sort":"排序", "rev":"倒序", "app":"逐项追加", "div":"整除",
    "nest":"嵌套推导", "offset":"偏移写入", "const":"常量写格", "if":"条件分支",
    "base":"复制行模板建底图", "cpy":"按行切片建图", "read":"按索引取值写格",
    "while":"条件循环", "index":"位置查找", "set":"集合", "gen":"生成器",
    "mod":"取余", "cond":"分支赋色", "list":"列表返回", "sum":"汇总",
    "ext":"极值", "slice":"区间切片", "multi":"多处返回", "count":"计数",
    "exp":"表达式", "var":"变量返回", "comp":"列表推导",
}
RULES = {
    "object_relation_component":"连通块属性映射", "paint.holes":"封闭空洞着色",
    "color_remap":"一致颜色替换", "mask.empty":"双面板同时为空的掩码", "mask.both":"双面板同时占用的掩码",
    "local.degree":"邻域占用度", "crop_non_mode":"裁去主色背景", "mirror_hv":"双轴镜像平铺",
    "mirror_h":"左右镜像平铺", "d4_fliph":"左右翻转", "lines.cross":"行列交叉延展",
    "crop_non_mode+color_remap":"裁背景后换色", "d4_rot270":"顺时针旋转270°", "wrap":"循环平移",
    "repeat":"块重复", "line.span":"同色端点间填线", "extract":"提取连通块包围盒",
    "d4_rot90":"顺时针旋转90°", "source":"沿轴从首个非空格延伸",
}

def feature(z):
    if z=="-":return "未返回"
    tags=z.split("+")
    useful=[t for t in tags if t in FEATURES and t not in ("if","multi","gen")]
    if len(useful)<2:
        useful += [t for t in tags if t in ("if","multi","gen")]
    return "＋".join(FEATURES[t]for t in useful[:3])+("（缺必需色）" if "noColor" in tags else "")

def programs(x):
    labels=[]
    for tag,status in zip(x["pf"],x["ps"]):
        if status=="c":
            labels.append("取消" if tag=="-" else feature(tag)+"有返回但验算状态为取消")
        else:
            assert status=="f"
            labels.append(feature(tag)+"未通过")
    desc="、".join(labels)
    if len(set(labels))==1:desc="均"+labels[0]
    if x["unique"]<sum(t!="-" for t in x["pf"]):
        desc+="（去重后"+str(x["unique"])+"份）"
    return desc

def describe(x):
    grade="对" if x["f"] else "错"
    final="对" if x["q"] else "错"
    gap="同值" if x["x"]==0 else "尺寸改变" if x["x"]<0 else f"差{x['x']}格"
    pre=f"快答{x['t']}ms 判{grade}。"
    post=f"定稿{x['m']}ms，较快答{gap}，判{final}。"
    if x["c"]:
        rule=RULES[x["c"]]
        meta=f"检查{x['checked']}个变换" if x["checked"] else f"候选计数{x['cnt']}"
        return pre+f"CPU 采用{rule}，覆盖{x['count']}组示例，{meta}。跳过脚本和模型投票。"+post
    attempted,completed,cancelled,errors=x["batch"]
    votes=x["votes"]
    assert errors==0 and sum(votes)+len(x["bad"])==completed
    text=pre+f"程序三路依次{programs(x)}。D4 发出{attempted}路，返回{completed}路"
    if x["bad"]:
        text+="，"+"、".join(OPS[i]for i in x["bad"])+"行宽不齐"
    if x["cut"]:text+="，其中一次到达长度上限"
    if votes and votes[0]==1:
        text+=f"，{len(votes)}份有效结果各一票，其中{x['asfast']}份与快答一致，保留快答。"
    elif not votes:
        text+="，无有效票，保留快答。"
    else:
        text+="，票数"+"／".join(map(str,votes))
        if x["alt"]:
            text+="，最高票未过颜色检查，改采唯一符合的单票"
        elif len(votes)==1:
            text+="，一致票确认快答"
        else:text+="，颜色检查未换票，选最高票"
        text+="（"+"、".join(OPS[i] for i in x["asfinal"])+"）。"
    return text+post

def load_atlas():
    metadata=json.loads((FINAL/'atlas3.json').read_bytes())
    assert hashlib.sha256((FINAL/'atlas3.jsonl.gz').read_bytes()).hexdigest()==metadata["sha"]
    out={}
    with gzip.open(FINAL/'atlas3.jsonl.gz','rt',encoding='utf8')as f:
        for raw in f:
            if 'z7ymbpick_' not in raw: continue
            row=json.loads(raw)
            if row['run'] in TAGS and row['kind']=='arc':
                out[row['run'],row['id']]=row
    assert len(out)==112
    for t,seed in zip(TAGS,(6101,6102)):
        assert metadata['runs'][t]['seed']==seed
    return out

def validate(ids,data):
    atlas=load_atlas()
    assert len(ids)==56 and set(data)==set(ids)
    for uid,row in data.items():
        assert re.fullmatch('[0-9a-f]{12}',uid)
        for key,tag in zip('ab',TAGS):
            x=row[key]
            r=atlas[tag,uid]
            assert r['observed']and not r['dropped']
            assert (r['fast']=='correct')==x['f'] and (r['final']=='correct')==x['q']
            assert r['last']==x['s'] and r['changed']==bool(x['x']) and r['calls_total']==x['n']
            assert r['cut_total']==x['cut']
            # Atlas timestamps are already rounded to hundredths of a millisecond.
            assert abs(r['fast_ms']-x['t']) <= 0.51 and abs(r['final_ms']-x['m']) <= 0.51
            if x['c']:continue
            assert sum(x['votes'])==r['evidence'].get('valid_votes',0)
            assert max(x['votes'],default=0)==r['evidence'].get('winner_votes',0)
            assert any(v.get('changed')for v in r['events']if v['event']=='arc_public_check')==x['alt']
    for side in 'ab':
        p=[r[side]for r in data.values()]
        print(side,'fast, final, gain, loss, calls, late gains',
              sum(t['f']for t in p),sum(t['q']for t in p),
              sum(t['q']and not t['f']for t in p),sum(t['f']and not t['q']for t in p),
              sum(t['n']for t in p),sum(t['q']and not t['f'] and t['m']-t['t']>=3000 for t in p))
        print('program statuses',Counter(''.join(t.get('ps','') for t in p)))
        print('views',sum(sum(x.get('votes',[]))for x in p),'invalid',sum(len(x.get('bad',[]))for x in p))
        print('final sources',Counter(x['s'] for x in p))

# These are post-hoc human annotations for logged anonymous records. The runtime never reads them.
NOTES = {
"02b77056049e": ("缩图分歧","五组示例都缩到同一尺寸且只用输入色。两轮都收齐八票，八种网格互异，最近一份也与快答差六格。脚本换用了排序、倒序和整除，仍未产出通过解。","固定输出分块数，比较块内主色、少数色与邻接统计的留一示例命中率。"),
"03ab389b7b2e": ("变尺寸失配","示例缩图、减少颜色且左右对称。两轮旋180与转置输出都行宽不齐，剩余三票中只有一份保留所查共性，快答也满足但失分。","先由输入确定裁切边界，再限制行宽并核对镜像轴，统计合法网格数和净改对。"),
"08c38f5cb5da": ("缩图分歧","示例压缩尺寸并保留色集。三条程序只形成两种语法树，八个视角全符合这些粗条件却互不一致，两轮逐视角相同。","检验按色块位置或分隔线划区能否比均匀切块更好地复现留出示例。"),
"10829f308615": ("颜色复核救回","三票支持单色候选，四组示例均含多色。转置路是唯一满足颜色条件的另选，两轮改采后均答对。首答与某个示例输出相同。","回放关闭颜色复核时的选择差异，并用允许单色反例的合成任务检验误切换率。"),
"1d8748de2159": ("多数票漏选","排序、集合与索引类程序均未通过。两轮八路均符合示例的缩图和减色特征，六票一致仍错。独立判分确认另一个得票候选正确，颜色检查无法区分。","固定现有候选，按可见示例的列归并与顺序关系重排，核对能否提升少数票且不破坏原正确题。"),
"1f8b24ef8e89": ("前景丢失","示例均保持输入尺寸及原有非零格的占用状态。两轮快答都擦掉部分原有前景，且只收回两幅互异视图。示例输入尺寸固定，不能据此强制待解图也取同尺寸。","检验仅保护原有前景占用、允许新格加入的约束，并对照不同尺寸输入。"),
"2042fa345d10": ("多数票漏选","快答与某份示例输出相同，又获六路重复确认。另两路各一票。独立判分确认两轮候选池均有正确网格，最多票仍然失分。","将重复列或行的取色顺序与输入对象的相对位置做留一验证，比较对两个低票候选的区分力。"),
"2168dee177c8": ("对象规则救回","三组示例占用位置不变而色集扩大。连通块属性映射给出一致输出，两轮各纠正九格，未触发程序复核。","构造形状相同、面积相同但位置不同的对象，检查属性碰撞时能否弃答。"),
"28cde5df658a": ("单票漏选","唯一一轮对一轮错的题。两轮四路结果逐路一致，唯有转置路满足三个示例共有的主对角对称性。该路与 A 的正确快答相同，B 的快答差五格且不对称。B 因四路各一票保留错答，独立判分确认漏选。","在所有示例都具备同一对称性、快答违反且只有一个候选保持时试验软重排，同时检查误改。"),
"29061eded9be": ("相对多数救回","四组示例均要求缩图和减色。八票中三票一致即可超过快答的两票，两轮均改对，强制过半会丢失本题。","比较独占最高票与严格过半两种门槛，保留相对多数可救回的用例。"),
"3af6e4fab43c": ("复制输入","快答逐格等于待解输入。公开示例保留原有非零格，不能据此推出无需添加新格。两种按行复制后循环改写的脚本失败，两路有效视角都不支持快答。","对照只延伸现有结构与原样输出，逐例检查新增格的方向和停止边界。"),
"3f29a1947b56": ("新增色定位","三例均保留原非零格并引入新色。只返回一份按条件写格的程序，未通过。四票中两路满足所查共性却不一致，快答也满足，无法只按色数决胜。","用原非零格作锚点比较外环、邻接数和方向三种新增格掩码，检验每组示例。"),
"408a17714422": ("变尺寸失配","公开示例输出均有多种颜色，快答却为单色。左右镜像路行宽不齐，两轮各有一次长度截断。其余五路均与快答尺寸不同，逆变换后没有重复。","先独立验证尺寸预测器，再对照定宽生成和延长上限，分别统计行宽错误与多色恢复。"),
"439b627ed78c": ("单票漏选","示例保持非零占用位置且减色。两轮四路都各一票，快答与最近候选只差一格。独立判分确认有正确候选，未标注是哪一票，不能据距离认定。","仅在占用掩码不变的任务上比较连通块内换色一致性，盲选后逐候选判分。"),
"44329e3fdd77": ("区域规则救回","示例保留原有前景并增加颜色。封闭空洞掩码修正了快答，两轮都在规则阶段完成。","加入边界有缺口的合成区域，检验四邻域与八邻域下的内外判断。"),
"488c6a9a8720": ("换色规则救回","四例均保留占用位置。按色值学习的映射修正快答中的三格，两轮命中。","打乱示例顺序并替换颜色编号，核验映射的一致性和未知颜色时的弃答。"),
"4cd0d9113fab": ("颜色改答仍错","三种提示仅产生两种程序，均从行副本出发按条件写常量。三个示例均保留原有非零格且增色。颜色检查让左右镜像单票胜过三票，但新网格和原快答都失分。","区分颜色数量与落点，给改采的单票增加邻域位置约束，和保留快答作配对评测。"),
"4d94afc8e6f2": ("面板规则救回","四例均缩小并引入输入中没有的颜色。双面板空位掩码通过全部示例，定稿与首答相差四格。","交换两块面板、增减分隔线，检查空位关系与颜色映射能否保持。"),
"65605f030538": ("快答守住","四例尺寸不变且引入新色。六个有效视角没有两路一致，也没有支持快答的票，保留快答两次都正确。","将此题纳入弱票重排的保护组，检查额外候选会否覆盖正确首答。"),
"65d121d627d2": ("邻域规则救回","三个示例都维持尺寸。局部邻接度筛选通过可见示例，两轮各改三格并答对。","对角接触与边界截断分别造例，检验邻接度的方向定义。"),
"680a7f602e6b": ("面板规则救回","缩图中双面板共同占用位置的掩码在三例上成立，两轮均纠正两格。","用仅一块面板有前景的反例区分交集与并集，再测试旋转后的对齐。"),
"6a313a3e8330": ("扩图分歧","程序均含倒序结构，未通过，公开示例都扩图且保留颜色集合。四路满足所查粗条件，但各自输出不同，快答也满足仍失分。","按边界是否重复区分镜像拼接与周期平铺，要求跨尺寸复现所有示例。"),
"6c3b72ad2e31": ("变尺寸失配","六例均缩图、减色并保持行间重复特征。程序出现模板建图与取余切片两种方向。左右镜像路格式失败，剩余三票与快答都不一致。","先比较重复段数量、唯一对象数量和颜色分组对输出长度的解释力，再验证组内选色。"),
"73c54ac92a25": ("裁剪规则救回","三组示例都缩图并保留颜色集合，输出尺寸可变。按非众数区域裁剪纠正了快答的尺寸。","在背景不是众数及两色并列时复核裁剪边界，约束歧义时弃答。"),
"73d07b9c2143": ("快答守住","示例均保留已有非零格并减少颜色种数。四路互异，两个视角保留已查共性，仍无充分证据覆盖正确快答。","对照只按色数改答与现有保留策略，统计错误覆盖比例。"),
"75a8dbed5975": ("规则确认","示例均扩图并呈双轴对称。CPU 双轴镜像平铺与首答逐格相同，两轮均对。","对矩形输入测试镜像轴和中线是否被重复拼接。"),
"78533d85d728": ("程序缺色","两份返回程序语法树相同。按行复制后分支写色，可写颜色的上界仍缺公开示例所需颜色。四路仅一票满足颜色数量，且没有一票满足所查全部条件。","在验算前检查新增色的可达性，对重复的程序改用掩码加颜色推断，检验覆盖率。"),
"78cad293b4ec": ("颜色计数丢失","三路模板写格程序语法树相同，均失败。三例都保持各色格数，快答退化为单色。四路虽含多色，却都破坏原颜色计数。","比较保持各色格数的一一位置置换与逐点独立改色，检查所有示例是否通过。"),
"8002b55a7570": ("单色退化","三例均多色且输出色数相同。A 的四张网格均为同一单色结果，票表没有备选。B 没有有效视角，仍给出同一错误快答。","当所有返回都违背示例的多色条件时，先生成前景占用掩码再填色，对照是否新增合法候选。"),
"82d9feee1c1c": ("镜像规则救回","三例均左右对称且扩图。快答破坏左右对称，规则镜像平铺纠正五格。","把左右对称检查与上下对称检查分开，验证能否避免选择错误轴。"),
"8c970dadc068": ("翻转规则救回","三例均保留每一行的颜色计数，快答不满足。规则直接左右翻转，通过示例并纠正定稿。","比较逐行翻转和整体旋转，在非方形反例上检查是否混淆两个轴。"),
"985ac46dc885": ("区域规则救回","三例都保留非零格。行列交叉延展的规则取得一致结果，修正快答。","构造两条延展线的交点冲突，检验覆盖顺序对输出的影响。"),
"98fbda2f0885": ("规则确认","输出尺寸随示例变化，先按背景裁剪再换色的组合与首答一致，两个种子均对。","分别消融裁剪与换色，检查单步是否能同时解释所有示例。"),
"9925f9ecaa5c": ("占用位置分歧","示例保持颜色集合及非零占用位置。A 没有视角返回，B 多出四份都满足这些条件的网格，仍然各一票，快答不变。","比较按连通块整体换色与按相邻位置传播，独立验证留出示例的对象对应关系。"),
"9941db1808bf": ("缩图分歧","三例输出尺寸可变，均减色且缩图。嵌套推导和按行切片未通过，八路全部互异。最接近快答的视角只差一格，独立判分未见正确票。","先学习尺寸与保留行列的关系，再用局部边界反例检查裁剪是否多取或少取。"),
"9e1733e2f843": ("旋转规则救回","三例都保持各色格数，但尺寸可交换。快答破坏格数，旋转规则连同尺寸一起纠正。","用宽高不同的矩形检验旋转后尺寸交换和逆变换。"),
"a0f4446b1d38": ("规则确认","周期平移和快答一致。示例都保持每列颜色计数，不能仅凭同色位置判断是否需要环绕。","在边缘放置非空格，检查循环平移和带截断平移的分歧。"),
"af546aa6516b": ("投票确认","六路形成四票和两票，四票候选与快答一致。两轮均未发生改答。","对照先验首答与无首答投票，检查少数视角对扩大网格的偏差。"),
"af5b79923c5c": ("换色规则救回","示例保留颜色种类和占用位置，但位置上的颜色可以变化。一致换色表覆盖了快答的系统偏差。","全局重命名颜色并打乱输入顺序，检验映射按关系而非编号成立。"),
"b0d88643347a": ("弱多数仍错","两轮快答相同，均不满足示例的减色及非零占用保留特征。B 比 A 多回两票，转置与旋270合成两票领先。定稿变了十格，仍违反减色特征。","将减色与保留占用分成两项软约束，在两票领先和多路并列时分别复测。"),
"b3f5b1c40f86": ("规则确认","四例均扩图且上下对称。块重复规则确认了正确快答。","用非对称图块区分相邻重复与交替翻转，核对重复方向。"),
"b48a5814e3b2": ("缩图分歧","三种程序分别出现底图写格、集合排序和极值筛选。五组示例均缩到固定尺寸，八路保留输入色集的子集，但没有任意两路一致。","比较先分割再统计与按对象直接抽取，要求同一方案复现五组输出。"),
"b98c461cb470": ("快答守住","公开示例需增色，唯一返回程序的可写颜色上界不足。四个视角互不相同，保持快答两轮均对。","将它作为程序缺色并不等于快答错误的反例，测试补色逻辑不覆盖正确快答。"),
"b9ea0c5d1bf6": ("复用示例失分","快答逐格等于某一组示例的输出，两个种子都错。四个视角都满足缩图及固定色集等性质，仍各自不同。只能确认相等，无法断言生成过程发生复制。","替换示例顺序做输入依赖性检查，并在新输入下验证分块关系是否仍成立。"),
"be23bd6ca33f": ("对称候选未选","快答同时破坏示例的左右、上下与主对角对称。去重后仅有一路视角，满足所查共性却不能超过单票门槛。独立判分未见正确票，故仅补对称约束不够。","把此题与单票救回的案例配对，检查增加对称性偏好后仍缺失的对象位置条件。"),
"bf1fb08dd434": ("前景丢失","唯一返回的程序含取余和索引写格。三例都保留已有非零格，但快答和两个视角都擦掉部分原有前景。","加入只允许补空位的周期延展候选，先验证起点与周期，再检查前景保留率。"),
"c3156b4e31fc": ("规则外推失败","三例都能用同色端点间填线解释。CPU 当前最低代价只有一个候选，快答与它相差十七格。两者都错且规则命中后不再生成，无法判断后续搜索本可否补回。","构造端点间有异色阻挡或多段同色的反例，比较整段填线与逐段连通两种解释。"),
"c4e04328c539": ("对象规则救回","三组示例保留各色格数，快答未保留。提取连通块及包围盒的规则取得一致结果并改变输出尺寸。","在最大与最小对象面积并列的输入上检查弃答行为及旋转方向。"),
"d2dfdfe14065": ("弱多数仍错","八路共七种网格，旋270和上下镜像形成两票，快答仅获一票。所有候选都满足缩图、减色和固定色数，弱多数改答三格仍错。","在分块候选中加入输入区域与输出格的对应约束，比较能否产生当前池外的新解。"),
"db71d508e612": ("旋转规则救回","示例保留各色格数，快答格数统计也相容，但宽高与规则结果不一致。顺时针旋转采用后两轮均对。","比较形状约束与逐格旋转验算，检查只看颜色计数会遗漏的方向错误。"),
"dc6b5dd3e1f1": ("颜色候选缺失","四例均保持占用掩码并引入新色。四个视角和快答全部违背固定色数，颜色检查找不到可替换候选。最高票退化为单色，仍被采用。","将前景定位和区域赋色拆开，保持占用掩码，再测试连通块属性映射能否补出缺色。"),
"e2a60ed6491b": ("非零格被改色","三个示例都没有把已有非零颜色直接换成另一种非零颜色。快答及四个视角均违反这点，程序中的追加、倒序和整除也未产生通过解。","分别枚举移动、擦除和空位增色，检查允许转移但不直接改色的候选能否复现示例。"),
"e4a6757e0cf9": ("规则确认","从首个非空格沿轴延伸的规则与快答一致。示例具有重复列，规则能在相同输出下保留多个解释。","加入同一行有多个起点的反例，核验延伸条件及方向选择。"),
"e7e605537e43": ("颜色复核救回","最高票违背示例共有的颜色种数，左右镜像对应的单票是唯一符合者。两轮均改采该票并答对，且定稿已接近验证时限。","保留该项作为限时回放保护例，检查提前停止是否导致正确单票尚未返回。"),
"f0e672b21637": ("错误快答获确认","三例均保留原有非零格。三票赢家复现快答，但擦除和改色均与示例共性冲突。另有三份视角通过所查粗条件，独立判分仍未见正确票。","在原占用位置锁定颜色后重新建候选，并比较只重排旧票能否带来同等覆盖。"),
"f7c1f60282a8": ("多数票救回","示例均缩成单色网格。八路中七路输出单色，颜色检查本身不能区分，五票候选超过快答的两票并改对。","比较候选的选色依据与可见对象统计，在单色条件无法区分时保护已有多数结果。"),
}

def main():
    data=json.loads(read_only((HERE/'arc_scan.py').read_text(encoding='utf8')))
    validate(NOTES,data)
    reserve={k:v for k,v in json.loads((HERE/'reserve.json').read_bytes()).items()if v['k']=='arc'}
    assert set(reserve)==set(data)
    docs={}
    for uid,row in sorted(data.items()):
        label,diagnosis,action=NOTES[uid]
        rec={'cause':label}
        ind=reserve[uid]
        assert ind['same_fast']==(row['fg']==0) and ind['same_final']==(row['lg']==0)
        for side in 'ab':
            x=row[side]
            nr=ind[side]
            line=describe(x)
            if not x['c'] and x['batch'][1]:
                assert nr['verified'] and nr['completed']==nr['mapped']==x['batch'][1]
                if not x['q']:
                    line+='独立判分在未选票中检出正确候选。' if nr.get('reserve') else '独立判分未发现正确票。'
            rec[side]=line
        rec['diagnosis']=diagnosis
        rec['next']=action
        docs[uid]=rec
    assert len(set(v['diagnosis']for v in docs.values()))==56
    text=json.dumps(docs,ensure_ascii=False,indent=2)+'\n'
    assert all(x not in text for x in ('bank-','def transform','[[','--Example','--Test Input--'))
    (HERE/'arc.json').write_text(text,encoding='utf8')

if __name__=='__main__':
    main()
