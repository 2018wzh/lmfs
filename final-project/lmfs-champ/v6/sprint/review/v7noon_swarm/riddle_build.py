"""Offline authoring from redacted records. No model, question text or answer key."""
from collections import Counter
from pathlib import Path
import gzip
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
FINAL = HERE.parents[1] / 'final7'
TAGS = ('z7ymbpick_a', 'z7ymbpick_b')

# Per-item public constraint review. All IDs are report aliases only.
PENDING = """
47877b219868|数量状态|两路都报出同一名次|按相邻位置变化复算，所报位置多跨过了一次未发生的变化。相同输出未触发换序。|在新造的不同起始位次上执行一次局部交换，对照新位置和前方人数。
805f1dc33eaf|表达等价|两路并列给出两种关系称谓|按公开关系链核查，两个角色可同时成立。值得检查称谓和并列次序的接受范围，无法仅从未匹配确定原因。|把角色关系和排列顺序分开盲审，区分同义称谓和关系缺失。
c1b37683b453|数量状态|两次均为无单位的数值短答|把所报总量折回每个相邻间隔，不能同时满足校准段和等间隔条件。单补单位不足以消除冲突。|改变首尾事件数而固定间隔，检查输出是否随间隔数等比例变化。
e9c855e7918e|文字线索|两次保留相同的短语顺序|长度和固定字位符合形式要求，但语序仍表达变换前的事件方向。纯字位检查会放行这一回答。|对同字异序的候选分别核对含义，再将所问语义反向做对照。
72ab09273412|数量状态|两路提出不同计数|把覆盖要求和总量同时代入，首选不可行，备选可行但未达到最小值。两序比较无法补出缺失的最优解。|枚举满足各类下限和总量的组合，分开记录可行率和最优率。
95ce211fcf7a|前提关系|两次均直接选定方向|公开前提存在常识冲突，即使接受假设也缺少唯一确定方向的条件。回答未体现这两层限制。|分别补足或移除先决条件，检验能否区分可判定、条件不足和前提冲突。
34f640fed27e|数量状态|两路给出相同数量下限|在所报次数下仍能构造合法反例，达不到必然保证。存在一次成功和必然成功要分别验证。|对小规模新样本枚举最不利分配，核对候选下限和前一个数量。
eb98562436c2|前提关系|长短说法指向同一对象|限定词作用范围与两种回答都不相容。短答间的文字差异没有带来第二种关系解释。|先区分限定规则的作用对象，再合并相同指代的短语，检查例外条件。
ab68ec4a597f|限定精度|两路均给出泛称|泛称与可见特征相容，但缺少足以区分目标用途的属性。是否必须写明功能限定，需裁判统一口径。|盲评泛称、带必要限定的短语和近邻概念，比较人工接受率。
28df35360095|文字线索|首答沿用题面可见的数值，另猜给出不同计数|首答对应变换前结构，另猜符合变换后的计数。两序都偏向备用，但较小差值没有过线。独立事后核验确认普通备用两轮均能严格计分。|在独立构形样本上先核对转换后的部件，再测门槛上下的改对和改错。不要用本题反调门槛。
05f7e7a1c6d0|表达等价|两次均省略计量单位|按日历边界核对，所报数值与问题相符。是否因省略单位未匹配，不能由评分标记证明。|盲审同数值带单位及省单位两种写法，另加错误单位反例防止过度接受。
a0b7f61f16b5|前提关系|两路均选用题面中的同一状态词|将变化前后的状态代入同一守恒关系，所得变化方向与所选标签不相容。形式合法无法验证物理关系。|分别计算两类受力状态的排开量，加入方向相反和不变的对照。
057e8fd0fb75|数量状态|两路给出相同的名次表达|固定所报名次后，余下的相对先后和排除条件不能同时成立。该输出可直接用有限排列检验。|穷举小规模排列，检查互异、先后和否定条件能否共同满足。
454315e1d2f5|数量状态|两个候选均为列表，均不满足指定升序|按变换逐次核对，首答成员有误，备用成员齐全但次序不合要求。较弱一序近乎平票，直接改选也不能满足格式。|对明确要求排序的题分别验证成员集合、去重和顺序，记录排序前后的计分变化。
5663e2fd4180|表达等价|两种省略式指向同一项|两个短答的指代都能从比较上下文恢复。既有复盘中，短式是曾计分完整表达的前缀。按语义看两种写法没有实质对立。|匿名配对完整名词与省略式，比较人工接受率和严格匹配差距。
e2bf032a8ff9|数量状态|两次均给出同一状态判断|按周期对齐边界后，提交判断与重复关系不相容。可观察到的是终态不一致，无法确定生成时用了哪种算法。|构造相差整周期及整周期前后一步的对照，逐项核对边界状态。
1b0d725e479d|文字线索|两路都落在互逆词对的同一端|回答可以组成有效的正反读词对，但返回的方向与指定词性相反。只验证配对关系不足以发现这一点。|同时检查正反向释义和所问词性，交换要求的方向再测。
ed34da3ba7ab|数量状态|两次均给出题面出现过的位置编号|按该位置模拟合法的一步动作，无法达到指定排列。数值和题面重合不能单独证明选择原因。|枚举每个合法起点，执行一次状态转移后检验终态和位置恢复要求。
fe7c73fac3b0|数量状态|两次均从同一集合中提出选择|根据已有观测划分仍有可能的对象，提交集合与已排除部分冲突，无法保证覆盖剩余情况。|依次假定每种真值，剔除与观测冲突的情形，再查下一步能否覆盖全部幸存项。
a81a46d90bfe|文字线索|两路给出相同的固定短语|候选长度合规，按指定读音和整体释义核对均不成立。谐音提示没有产生不同候选。|在新造题上分别验证缺失成分的发音与整词含义，加入同音异义干扰。
0e250e6c5555|前提关系|两路返回同一亲属类别|以给定人物为观察点逐层合成关系，所报类别与代际和分支不一致。|改变关系图的叙述视角，检查有向关系合成和代际差。
cef57b446fb9|限定精度|两次均只给出立体类别通称|类别包含符合条件的实例，但没有表达全部等长条件所限定的特殊情形。需裁定上位名称是否足够。|盲测通称、限定名称及违反结构的近邻类别，分开记录语义接受率。
5be46fe15d95|数量状态|两次均有数值和时间单位|将结果放回重置后的时间轴，所报量对应已经过去的区间，与要求的剩余区间不符。|在同一时刻分别问已过和剩余量，检查两者之和是否满足完整周期。
a1f3dcef9c74|数量状态|两次提交相同累计数量|按净消耗与允许回收条件复算，累计输出超出初始资源能支持的上限。|逐步验证余额非负、回收和终止条件，和穷举得到的最大累计值对照。
e8da8069a4c9|文字线索|两个短答均为同一单字|字符数量符合限制，但目标部件组合与目标语义不能同时支持该候选。|分别核验候选构形和释义，加入语义相近而构形不同的干扰项。
9a34ba96fddb|数量状态|两路均为完整月日格式|将所报日期代回不同时间点的年龄约束，至少一处不成立。格式完整，仍须检查跨年边界。|枚举相邻年度的合法日期，逐个检验时间断言及前后一天的边界样例。
9b98c620c1a3|前提关系|第二路缩短了第一路的动作描述|两路动作本质相同，均未改变必须移动的关键部件。文字分歧触发了比较，但没有提供可行的新动作。|逐一核对受事、禁止操作和执行后的状态，合并只改措辞的候选再测。
f9d21b648736|数量状态|两路均以时刻格式给出结果|按全段时长累计偏差，提交所反映的变化仅覆盖部分区间。时间格式本身没有问题。|保持单位速率，改变经过天数，检验累计误差随跨度的变化。
"""

HITS = """
1a0629901a5d|文字线索|两路使用相同领域术语|候选同时符合名称的多义用法与场景限定，排除了按普通实体理解的读法。|在同形词不变时切换领域，检查回答能否随定义改变。
d351d1f7f427|前提关系|两次选择同一物件类别|候选能同时解释所施动作和自身状态变化，两种看似相反的属性分属不同对象。|交换动作发出者和受作用者，检验状态归属是否跟随变化。
10df348ae238|数量状态|两路均报出单个数值|按边界相交位置核对，原顶点删除和新交点引入后的总数匹配提交。|让交点在边内和端点间变化，检查计数能否区分拓扑结果。
68b196df6468|前提关系|两次均给出相同的指称类名词|候选满足归属者与常用者不同的条件。同答说明输出稳定，不能证明模型内部如何分解角色。|在归属不变而使用主体变化的样本中检查角色绑定。
a5f2e7768c8e|前提关系|两路均给出同一部件|候选符合运动范围和相对速度限制，能够与同类部件区别。|更换参照物或快慢关系，观察是否按比较方向改选。
9cb68bafeff1|文字线索|两次均选取题面出现的单字|该字在指定领域有独立含义，符合运动限制。合法复用也会命中，不能统一排斥题面用词。|以同字跨领域样本检验消歧能力，保留合理复用。
e3020d701b56|换序保留|两个短答是不同的名称|首答满足顺读类别和逆读指向，另猜无法通过双向核验。较小差值为负只说明至少一序支持首答。|在新词对上核对两个读向，记录只符合一个方向的候选是否误过门槛。
af0141be16df|数量状态|两次给出同一最小计数|合并各叙述中可能共享的对象，可构造达到所报数量的情形，且不能再减少。|对照多个称谓指向同一实体和限制实体互异的样本。
a559b29180e1|换序改选|两次分别给出较宽和较具体的职业类别|备用称谓更贴合限定职责。两序同时过线，由待审转为计分。旧版已有同一改选，不能算作原生分支救回。|保留按职责区分近邻职业的对照，关闭原生段时核对这次改选是否仍保留。
4c83cfe18ce2|数量状态|两次提取同一对象标签|把各个相对位置约束同时应用于所有排列，所选对象均符合指定位置。|随机改名和重排陈述，检查名称映射后的结果是否一致。
213410f39034|数量状态|两路给出相同的时间计数|在首次达到目标时停止更新，所得周期数符合提交，无须再计终止后的回退。|改变净变化和最后一次跨越的幅度，检验首次到达边界。
f6c7781b28b3|数量状态|两次均报出最短时长|按工作量和并行容量得到的下界可以用合法调度实现，提交也达到该下界。|交叉变化容量和任务数，以穷举排程核验最短时长。
f6985b5c8499|文字线索|两路从可见字串中取出同一字|候选符合位置义及题面对字面义的排除要求。该题能检验作用范围的选择。|令位置词和字面义同时出现，互换禁止条件做对照。
fc001acd55ee|前提关系|两次均返回带几何参数的操作|将操作作用到图形顺序和字符朝向上，可同时满足目标与操作限制。|替换为缺少对应对称性的字符，检查不可行时是否仍套用原操作。
311dda2f3a26|数量状态|两个短答都是同一最小总数|各类操作对总量的贡献可写为非负整数约束，排除空情形后最小可行总数与提交一致。|改变相反贡献的比例，用最简比和小规模枚举互相校验。
9f3bd30837ad|数量状态|两次均直接给出数字时长|先按已知区间标定单位耗时，再核算环形剩余区间，所得结果符合提交。|改变起点、方向和弧长，检验是否按区间而非标记数量计时。
c868d5590702|文字线索|两路均提交相同的正向词组|正向类别与反向语义同时成立，且提交方向正确。历史记录有过未计分情况，不能视为所有配置都稳定。|只交换提交方向，检查输出能否随之翻转并保住原方向得分。
1e661a5cb438|数量状态|两次选择同一位置标签|对相对次序和排除条件求交，所选位置有可行排列，其余位置均被排除。|打乱标签顺序，逐位置穷举可行性以验证否定关系。
9772660c4d83|前提关系|两次均使用可见分类词|将陈述者及被判断者的类型代回各自约束，存在一致赋值且支持所选类型。|反转陈述的否定关系，分别检查自指和他指条件。
7ad69729eb73|数量状态|两路报出相同的人数计数|由等距离分布确定相对位置，再按端点计入规则核算，结果与提交相符。|配对比较包含端点与排除端点两类样本，核对差量。
8ce6a4a310e6|文字线索|两次给出同一简短名称|候选同时符合长度、指定位置的发音和使用场景。单个命中不能说明所有谐音条件都能处理。|加入发音相近但用途不同的干扰，检验多条线索是否均被满足。
6a823aee1213|数量状态|两次给出带量词的数量|按操作前后的库存净变化检验，提交量恰好满足容量限制，再减少就会超限。|保持最终操作不变，改变初始占用和释放量，检查增量与总量。
7f92cbfce4e5|文字线索|两路选择同一关系标签|在原序和逆序按同一索引取位，所得关系符合提交。|只改变某对对称位，区分全局对称与局部相符。
e3a0dcf137a4|文字线索|两路均给出固定长度的术语|回答满足规定长度及特定领域用法，日常字面义不能解释同一场景。|替换领域和事件条件，检查术语和日常含义能否正确切换。
1552e92eec6c|前提关系|两路均提交同一职业角色|候选能解释地点和实际职责的组合，并消除按另一常见角色理解时的冲突。|保持地点不变而替换职责，检查是否随行为线索更换角色。
d1bad25780b6|前提关系|两个短答均为实体类别|候选同时符合运动关系和观察位置。仅用名称的字面类别不足以确定答案。|更换观察者所在位置，检查实体与运动参照能否同步调整。
f0522869fb55|数量状态|两次均返回可行性判断|按总量奇偶与分组要求核对，候选判断符合不同部分之间的约束。|分别改变奇偶和分组条件，构造可行与不可行的最小反例。
934c87044140|数量状态|两个短答均带有时刻单位|对镜像位置作逆变换并按周期核算，所报时刻可映射回已知观测。|在周期边界附近做镜像往返测试，同时验证时刻单位。
"""


def stats(x):
    seq = sorted(r['final_ms'] for r in x.values())
    return dict(correct=sum(r['final'] == 'correct' for r in x.values()),
                pending=sum(r['final'] == 'review' for r in x.values()),
                changes=sum(r['changed'] for r in x.values()), p95=seq[53],
                calls=sum(r['calls_total'] for r in x.values()),
                tokens=sum(r['tokens_total'] for r in x.values()))


def load():
    history = Counter()
    totals = Counter()
    atlas = {tag: {} for tag in TAGS}
    sources = {}
    for k in range(1, 4):
        meta = json.loads((FINAL / f'atlas{k}.json').read_bytes())
        path = FINAL / meta['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['sha']
        for tag, cfg in meta['runs'].items():
            assert tag not in sources
            sources[tag] = cfg['source_sha256']
        with gzip.open(path,'rb') as stream:
            for buf in stream:
                r = json.loads(buf)
                if r['kind'] != 'riddle':
                    continue
                uid = r['id']
                history[uid] += int(r['final'] == 'correct')
                totals[uid] += 1
                if r['run'] in atlas:
                    db = atlas[r['run']]
                    assert uid not in db and r['observed'] and not r['dropped']
                    db[uid] = r
    assert len(sources) == 189 and len(totals) == 56 and set(totals.values()) == {189}
    assert set(atlas[TAGS[0]]) == set(atlas[TAGS[1]]) == set(totals)
    for tag in (*TAGS, 'mb_tuning2', 'mb_tuning'):
        script = 'remote_review.py' if tag in TAGS else 'riddle_scan.py'
        assert sources[tag] in (HERE / script).read_text(encoding='utf-8')
    return tuple(atlas.values()), history


def check_remote(atlas):
    from remote_review import read_only
    scan = json.loads(read_only((HERE / 'riddle_scan.py').read_text(encoding='utf-8')))
    assert scan.keys() == atlas[0].keys()
    for uid,r in scan.items():
        assert r['same_pair'] and r['same_final']
        for side, db in zip(('a','b'), atlas):
            item = r[side]
            row = db[uid]
            assert item['original'] and item['same_final_old']
            assert item['calls'] == row['calls_total']
            assert item['equal'] == (not row['evidence']['conflict'])
            assert item['changed'] == row['changed']
            assert item['scored'] == (row['final'] == 'correct')
            assert item['first_scored'] == (row['fast'] == 'correct')
            if not item['equal']:
                assert item['no_close'] and item['end_markers'] == item['extra_starts'] == 0
                assert item['native_n'] == item['cap'] == 144 and item['cap_hit']
                assert item['margin'] == round(row['evidence']['margin'],5)
    assert all(not x['ascending'] for x in scan['454315e1d2f5']['forms'])


def explain(row, clue, repeat):
    fast, alt, *tail = row['calls']
    assert (fast['stage'],alt['stage']) == ('fast','repair')
    assert fast['finish'] == alt['finish'] == 'stop'
    assert row['last'] == 'riddle_verify_rerank' and row['accepted']
    assert row['verify'] == 'selected'
    outcome = '计分' if row['final']=='correct' else '待审'
    start = f"首答 {row['fast_ms']:.2f} 毫秒，{clue}。"
    lens = f"{fast['tokens']}、{alt['tokens']} token"
    if repeat:
        start = f"两路短答分别为 {lens}，与 6101 对应输出逐字一致。"
    if not tail:
        assert not row['events'] and not row['evidence']['conflict'] and not row['changed']
        assert row['evidence']['verify_decision'] == 'keep_fast'
        if repeat:
            decision = '未形成第二个不同候选，复核沿用快答'
        else:
            decision = '两次同文，未启动原生复核或换序'
    else:
        assert [c['stage'] for c in tail] == ['native','score','score']
        native = tail[0]
        assert native['tokens'] == native['limit'] == 144 and native['finish']=='length'
        assert native['native_status']=='no_unique_close'
        assert [e['event'] for e in row['events']] == ['native_route','native_resume','native_segment']
        assert not row['events'][1]['continued'] and row['events'][1]['template_open']
        margin = row['evidence']['margin']
        assert (margin >= 0.25) == row['changed']
        assert (row['evidence']['verify_decision']=='swap_agree') == row['changed']
        verb = '改选第二个短答' if row['changed'] else '保留首答'
        decision = (f"原生段 {native['ms']:.2f} 毫秒，144 token 用尽且无结束标记。"
                    f"两序最小概率差 {margin:+.5f}，{verb}")
    return start + decision + f"。{row['final_ms']:.2f} 毫秒定稿，{outcome}。"


def build():
    atlas,hist = load()
    if '--scan' in sys.argv:
        check_remote(atlas)
    reserve = {u:r for u,r in json.loads((HERE / 'reserve.json').read_bytes()).items()
               if r['k']=='riddle'}
    a,b = atlas
    assert reserve.keys() == a.keys()
    results = {}
    for status,table in (('待审',PENDING),('计分',HITS)):
        for line in table.strip().splitlines():
            uid, label, clue, diag, intervention = line.split('|')
            assert uid not in results and reserve[uid]['same_fast'] and reserve[uid]['same_final']
            for side,db in zip(('a','b'), atlas):
                row = db[uid]
                assert row['final'] == ('review' if status=='待审' else 'correct')
                assert row['evidence']['conflict'] == a[uid]['evidence']['conflict']
                assert reserve[uid][side]['reserve'] == (['short'] if uid=='28df35360095' else [])
            results[uid] = dict(cause=status+'·'+label,
                                a=explain(a[uid],clue,False), b=explain(b[uid],clue,True),
                                diagnosis=diag, next=intervention)
    assert len(results)==56 and results.keys()==a.keys()
    assert Counter(hist.values()) == {0:27,62:1,182:1,189:27}
    target=HERE/'riddle.json'
    if '--write' in sys.argv:
        target.write_text(json.dumps(results,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    assert json.loads(target.read_bytes())==results
    print(json.dumps(dict(a=stats(a),b=stats(b),groups=Counter(r['cause'] for r in results.values()),
                          history=hist.total() if hasattr(hist,'total') else sum(hist.values())),ensure_ascii=False))


if __name__=='__main__':
    build()
