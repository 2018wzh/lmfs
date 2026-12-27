"""Join picture_scan.py's anonymized stdout to the two final atlas runs.

python -B -X utf8 remote_review.py picture_scan.py | python -B -X utf8 picture_build.py
"""
import gzip
import hashlib
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
F = ROOT.parent.parent / "final7"
RUNS = {"a":"z7ymbpick_a", "b":"z7ymbpick_b"}
TYPES = {"idiom4":"四字成语", "idiom":"成语", "continuation":"歇后语后半句",
         "person":"人物姓名", "place":"地名", "phrase":"四字词语"}
LOC = dict(zip("ABCDEFGHI", ("左上","上中","右上","左中","中央","右中","左下","下中","右下")))


def event(r, name):
    v, = [e for e in r["events"] if e["event"] == "native_"+name]
    return v


def evidence(q, s, r):
    calls = r["calls"]
    seg = event(r,"segment")
    turn = calls[3]
    assert r["observed"] and not r["dropped"] and r["accepted"]
    assert [c["stage"] for c in calls[:4]] == ["fast","repair","native_choice","native_continuation"]
    assert s["native_tokens"] == turn["tokens"] and turn["limit"]==239 and calls[2]["tokens"]==1
    assert turn["images"]==2 and seg["forwarded"] and event(r,"action")["prefix_preserved"]
    assert r["tokens_total"]==s["tokens"] and len(calls)==s["total"]==4+len(s["margins"])
    assert r["fast"]==s["first_grade"] and r["final"]==s["grade"]
    assert s["status"]==r["evidence"]["verify_decision"]
    assert r["changed"]==(s["status"]=="replace")
    assert (s["status"]=="replace")==bool(s["margins"] and min(s["margins"])>=.20)
    category = TYPES[q["category"]]
    if q["required"] and q["category"] not in ("idiom4","phrase"):
        category += f"限{q['required']}字"
    short = (f"两答同为{s['short_len']}字且同文" if s["pair"]["eq"]
             else f"首答{s['short_len']}字、另答{s['alt_len']}字，文本不同")
    region = seg["action"]
    native = f"选{region}（{LOC[region]}），双图续推{turn['tokens']}/239 token"
    if seg["state"]=="closed":
        assert s["closes"]==1 and s["opens"]==0 and turn["finish"]=="stop" and s["visible"]
        decision = event(r,"decision")["decision"]
        n = s["visible"]["n"]
        role = {"confirmed":"确认首答", "new_proposal":"提出新候选参与双序",
                "no_consensus":"产生第三解，原两答已分歧，第三解未参加打分"}[decision]
        native += f"，合法闭合，{n}字短答{role}"
    else:
        assert seg["state"]=="no_unique_close" and not s.get("visible")
        if s["opens"]:
            native += f"，第{s['open_pos']+1}个 token 重开"
        native += "，有结束标记仍不合规" if s["closes"] else "，无结束标记"
        native += "，触顶退回短答" if turn["finish"]=="length" else "，自行停止后退回短答"
    if s["margins"]:
        decision = "改选另答" if s["status"]=="replace" else "留首答"
        arb = "备选两序优势 " + " / ".join(f"{m:+.5f}" for m in s["margins"])+f"，{decision}"
    else:
        arb = "未另行打分，留首答"
    outcome = "计分" if r["final"]=="correct" else "待审"
    return f"{category}，{short}。{native}。{arb}，终答{s['final_len']}字{outcome}，首答{r['fast_ms']:.2f} ms，定稿{r['final_ms']:.2f} ms。"


def build():
    if not __debug__:
        raise RuntimeError("Assertions required")
    scan = json.load(sys.stdin)
    reserve = {k:v for k,v in json.loads((ROOT / "reserve.json").read_bytes()).items() if v["k"]=="picture"}
    for phase in RUNS:
        assert {k:v[phase]["reserve"] for k,v in reserve.items() if v[phase]["reserve"]} == {
            "089609e81ceb":["native"], "b05ba91dfc48":["native"], "dce43172be1b":["short"]}
    meta = json.loads((F / "atlas3.json").read_text("utf-8"))
    path = F / "atlas3.jsonl.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["sha"]
    tab = {t:{} for t in RUNS.values()}
    with gzip.open(path) as f:
        for row in map(json.loads,f):
            if row["run"] in tab and row["kind"]=="picture":
                tab[row["run"]][row["id"]]=row
    notes = {}
    for line in NOTES.strip().splitlines():
        k, cause, diag, plan = line.split("|")
        assert re.fullmatch("[a-f0-9]{12}",k) and k not in notes
        notes[k] = (cause,diag,plan)
    assert len(notes)==56 and scan.keys()==notes.keys()==tab[RUNS["a"]].keys()==tab[RUNS["b"]].keys()
    output = {}
    for k,q in sorted(scan.items()):
        assert q["same_final"] and q["same_view"] and all(q["a"]["matches_old"]+q["b"]["matches_old"])
        records = {key:evidence(q, q[key],tab[tag][k]) for key,tag in RUNS.items()}
        for phase in RUNS:
            external = reserve[k][phase]
            if external["reserve"]:
                kind = "原生候选" if external["reserve"]==["native"] else "普通另答"
                records[phase] += f"独立事后复判显示未选的{kind}可计分。"
            elif "native_match" in external:
                records[phase] += "原生候选经独立复判" + ("命中。" if external["native_match"] else "未命中。")
        cause, diagnosis, plan = notes[k]
        output[k] = dict(cause=cause, **records, diagnosis=diagnosis, next=plan)
    for key, tag in RUNS.items():
        r = tab[tag]
        assert meta["runs"][tag]["seed"]==(6101 if key=="a" else 6102)
        assert sum(x["final"]=="correct" for x in r.values())==34
        print(tag,Counter((x["final"],event(x,"segment")["state"], x["calls"][3]["finish"]) for x in r.values()))
        print("extra open",Counter((s[key]["open_pos"], s[key]["closes"]) for s in scan.values() if s[key]["opens"]))
        print("calls,tokens,median_ms",sum(x["calls_total"] for x in r.values()),
              sum(x["tokens_total"] for x in r.values()),statistics.median(x["final_ms"] for x in r.values()))
    print("groups", Counter(x["cause"] for x in output.values()))
    (ROOT / "picture.json").write_text(json.dumps(output,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


NOTES="""
089609e81ceb|原生提案被挡|题目要姓名，原两答都给出典故中的动作。右中窗覆盖关键情节。原生等长新答与首答无共同字，独立复判可计分，但两次排序的优势一负一正。只降低非负阈值无效。|先对两个候选做姓名与动作的类别盲判，再比较交换选项后能否保住符合身份要求的候选。
10ca815dd943|惯用形式待核|两路短答抓到动作和对象，词序是否惯用需复核。中央窗只突出局部，原生另提两字短语，与原答仅一字重合，两序均强烈不支持替换。公开要求未限定四字。|用完整图核验动作先后，独立检查短语完整性。比较按习用词序生成与直接补字，禁止统一硬限四字。
17acf7041267|续句错位|两答都符合明示字数，却停在图中的人物标签，未体现续句的谐音落点。中央窗只覆盖部分角色和中间物件，续推也未产出合规异文。|区分人物标注与所求下句。在同一谐音关系的不同画法上测是否仍重复角色名。
19f582db4795|近义表达待核|终答原样出现在题干释义里，且与另一幅构图不同的待审题同文。小主体与被阻止的动作分处两侧，中央窗不能同时放大两处。近义是否可收尚待审。|固定释义，改变上下位置或取消否定，检查答案是否随图而变。将照抄释义用作复核信号。
257b08796447|关系待核|输出涉及方位，但图中外围的重复单位和汇聚关系未被完整表达。居中放大会裁去外围部分计数依据，续推没有可判候选。|全图先数围绕中心的单位，记录各自朝向，再比较候选是否同时满足数量、方向和惯用表达。
4055680114f4|近义表达待核|首答与释义接近。图中两侧附加结构与主体的连接可能影响解释，左下窗只包含部分连接。没有重复开启，仍跑满预算而无结束标记。|对照完整轮廓和两侧连接均保留的视图，分别测试有无附加结构，确认候选是否使用这一差异。
47c763210efe|惯用形式待核|两个短答都只含三字，覆盖主要对象但关系成分可能残缺。下中窗切去上方辅助符号，原图仍在。题目没有写明字数，不能仅凭三字定错。|以完整惯用形式和关系是否齐全为复核目标，记录完整短语的新增覆盖，避免机械补成四字。
4c58d241b84f|续句错位|学生概括了画面主体及数量，超出明确字数，未交代下方的否定关系。双图续推仅三个 token 即停止，未闭合，与预算耗尽的失败不同。|先判前半句和结果句，单独测明示长度的后半句生成。检查短停是否仍因缺结束标记被丢弃。
4ea02bb006dc|续句错位|首答和另答都复述前段情境，超过明示字数。两轮均首位重开，第二轮虽有结束标记却已触顶且格式不合法。没有第三个可用候选。|先验证只续写所求分句能否降低超长率，再分别记录首位重开与余量不足。只放宽解析不能证明有效。
58f31834a7e9|近义表达待核|终答完整照搬题干里的释义，与另一待审题同文。两侧重复文字和相反方位也可能支持该解释，不能仅凭复用判误。中央窗没有覆盖两端全部文字。|对照相同释义、方向不同的合成图，检查是否区分左右关系。盲审可接受近义表述。
76411d37e577|关系待核|候选能对应画面内层文字，未体现外围大字形与嵌套位置。中央窗容易突出内层，外轮廓需从原图读取。两答始终一致。|分别提取外轮廓、内层文字和内外关系，再测试只移动内层位置能否改变答案。
8e0a57f24df5|近义表达待核|答案贴近劝诫含义，但重复次数与从先到后的安排没有明确体现。左下局部只保留一部分序列，双图续推未闭合。|用重复次数变化和反向排列做独立对照，核查是否会分别响应数量及次序。
9a158e0480b6|近义表达待核|首答给出与释义接近的惯用表达。图面有两组不同载体上的重复单位，仅看中央窗难以逐组绑定。现有输出无法证明是否分清两组。|先按载体分组再读关系，用只替换其中一组的图对检验。将同义性与图面覆盖分开盲审。
b05ba91dfc48|第三解未参评|两路原短答都偏同向，公开图的两条方向相反。下中窗突出下方方向。原生第三解长度合规且有反向用语，独立复判可计分，但因前两答已分歧未参加仲裁。两序分差只属于原备选。|保留第三解并按公开方向关系盲核。做三候选与旧两候选同预算对照，另记第三解独中数。当前不补分。
be1b65e846a1|关系待核|答案抓住显著主体，却没有明确表达动作的起点与方向。左下窗覆盖起点，避开另一端的标注。续推自然停止时缺结束标记，调高上限未必有用。|记录箭头出发端和目标端的对应，测试箭头反转后的候选变化。单独复测自然停格式。
d630d477b889|续句错位|唯一实际换答。首答长度合规但语义待核，新答重述前半段且多一字，两序优势却都超过0.998。原生未闭合，替换来自常规另答。两答均待审。|在仲裁前先验所求分句和明示字数，排除确定超长的候选并另记无合规备选次数，不能把保留原答当救回。
d7f7c12cffff|关系待核|输出与大面积背景明显关联，未解释动作工具与目标之间的空间错位。中央窗覆盖操作主体，却不完整包含工具末端与目标。|以端点和目标是否接触为可核对条件，比较含两者的全局视图与原中央局部的候选差异。
dce43172be1b|普通另答被挡|两短答对主体和场景的侧重不同，均能解释部分动作。下中窗保留动作落点，未包含上方主体全貌。未选的普通另答经独立复判可计分。两次负差只说明备选不领先，无法区分首答占优与弃权占优。|区分故事名和习用成语，盲核两个候选的语义与体裁。记录弃权是否压过备选。
e0ab11c99405|身份错位|题目索取人物姓名，答复是身份称号。两者长度相同，单靠字数无法发现。中央局部偏向中间线索，需由整图连接典故。|让第二路只验证人名与称号的区别，在同类身份干扰样本上检查有无姓名独中。
e96ebcfa7181|近义表达待核|输出与另一道近似构图的备选相同，未显出额外环境线索的区分作用。左下窗不能覆盖两侧的附加线索。重开发生在续推中段，首位限制覆盖不到。|保持主体不变而改变附加环境，检查候选响应。把中途重开和开头重开分开统计。
f639dbaea241|续句错位|两答均给出与单一主体相关的另一熟语，缺少图中角色替代关系及其对应的结果句。题面未指定字数。居中的箭头需与两端一起解释。|将两端角色和动作配对后再续句，测试调换角色时是否仍只按单一主体联想。
ff5da64f3019|近义表达待核|答案在含义上与解释高度接近。图中起点共享而终点分离，可提供更具体的字面对应。左下局部没有同时包含所有终点。|全图核验起点、终点及数量，比较释义匹配与图面逐项匹配。先做同义盲审再判收益。
0823e55ab55a|短答命中|带释义的成语题，终答与题干无共同汉字。左下窗续推没有重开，仍未在限额内给出闭合候选，得分来自短答。|将无重开但超长的续推单列，比较压缩视觉检查提示后能否缩短尾部时延并保持原答。
14537c16fbae|短答命中|地名符合明示长度，只与题干重合一个字。双图请求提前自然停止且无结束标记，不是触顶。|在地名组比较仅保留合规同答与增加格式修复，分别统计停时、有效候选和地名回退。
2a04ae0cbf9d|短答命中|两次短答均满足四字要求，和释义没有共同汉字。下中视图后极短自然停止，无法作为第三票。|将极短且无结束标记的返回与长截断分开测，确保它不会增加同答置信度。
3e60e9efff70|挡住原生异文|原生备选与首答同长度，按字计有三个重合，表面接近但独立复判未中。保留原答避免回退。|用只改一个字的近形或近义干扰对检验逐项线索覆盖，要求相同长度的干扰不能越过双序门槛。
4252d93d4b57|短答命中|图中两组局部与方向需成对解释。下中窗不能同时突出两端。两轮续推均有结束标记，却在开头再次生成开启标记，仍被拒绝。|验证续推起点与模板拼接，统计首位重开减少后能否保持两端方向配对的命中。
435ba604faf5|短答命中|地名按三字构词要求命中，终答没有直接复用题干用字。依赖局部文字的构词任务不适合一概惩罚图中文字重合。|在图文组合变体中分别换掉图标和文字，观察构词是否对应变化，保留现有地名结果作保护项。
48abcd6edbb7|短答命中|两字地名符合题意，终答与题干有一字重合。左上窗属于少见选择，两轮都无重开却耗尽续推额度。|在同类地名变体上比较左上窗、中央窗和无窗口三种成本，不能据一次命中认可左上窗的价值。
48af8079e51b|短答命中|语义提示下两次均给出未在题干出现的四字表达。双图续推含一对开启和结束标记，因模板已经打开而不能接纳。|先测试约束续推第一步，核对合法闭合率与原先命中题回退数，避免直接宽松解析重复标记。
4ee52d297ff9|跨轮路径变化|两轮同一典故题的短答和裁剪相同。第一轮生成同长度异文并进入双序，独立复判未中。第二轮无合法新候选。两轮均保住首答。|在相同输入下复测格式终止的一致性，分开统计候选变化和实际得分变化。
593d73d8f22f|保留异文首答|两个短答共享两个汉字。图中需要同时比较分组数量和相对大小，首答对应较完整。原生未闭合，双序只比较原两答。|成对改变分组与尺度，分别测试计数和大小证据。两序优势为负时不自动推断另一候选语义错误。
62c348ee8b4e|短答命中|释义与终答有两个共同汉字，未原样复述题干。中央窗续推重开，短答已足够计分。|把部分字面重合与完整照抄分开评估，防止对正确复用的词素作过强扣分。
64ccf24bf38f|挡住原生异文|原生候选和首答具有完全相同的字集合与重数，但顺序不同，独立复判未中。双序强烈保留了原有语序。|将仅重排字序的候选当独立干扰项，核查是否正确绑定图中先后关系，不能按字袋直接合并。
6b7bd9ecf3c1|原生确认|原两答用字相同但顺序不同，均可联系图面。原生闭合短答确认首答，备选回写为首答后跳过双序。终态同答不等于初始两答一致。|保留原始异文及确认来源，对照有无原生确认时的仲裁调用数和命中率。
73b533d79a2a|保留异文首答|两种成语仅共享一个字。原答对两个主体的解释较完整。续推很快自然停止，实际依靠两次打分保留首答。|用改变第二主体的合成对测试，比较两个候选的主体覆盖率，检查表面贴近第一主体的干扰。
76db5d66c9dd|短答命中|释义与四字结果无字面重叠。两次首答一致，原生额外开启和触顶没有改变可提交的短答。|设置释义近义改写对照，检测两次生成是否仍一致，另计停用冗余续推能否节省时间。
78fc725791d4|短答命中|明示四字的释义题，快答和另答完全一致。两轮均在中央窗双图续推首位重新开启，直到预算结束仍无候选。|在同答、格式合规的释义组单独比较续推开关，记录异文独中和对原命中的损害。
7d4e2f4b386c|短答命中|右中窗两轮都被选中，续推状态并未因选择偏右区域而闭合。计分文本满足四字要求且未复用题干用字。|保留完整图作为控制，对比右中局部是否真的带来新的有效表达，禁止把区域选择直接当视觉贡献。
7d55754f7c68|短答命中|四字输出与题干重合两字，现有严格评分认可它。首位额外开启使续推未能贡献第三个可用候选。|对具有相同部分用字但不同关系的图对复测，区分合理复用与题干照抄。
81466d993d39|短答命中|释义没有直接提供终答用字。原生续推只运行极短一段便正常停下，无唯一结束标记，首答承担全部得分。|核验极短自然停在不同模板下的频率。不要将未闭合输出直接当已验证的答案。
88a2ca96e899|短答命中|符号类四字题两路短答稳定，中央窗后重新打开生成段并触顶。没有独立的符号识别证据可归因给局部图。|在符号位置交换对照中检查同答是否随相对位置改变，并记录合规的第三候选覆盖率。
8f8607529dd4|原生确认|四字首答与题干只共享一个字。短程双图续推合规闭合，第三答仍指向同一结果。三次同答均来自一个模型。|分开比较两答共识和第三次确认的校准效果，保留固定共享预算下的时延对照。
9792345de59c|跨轮路径变化|两轮第九个续推 token 都重开。第一轮耗尽额度未闭合，第二轮自然停止且有结束标记，均不符合协议，首答计分未变。|检验限制整段重开与仅约束首位的差异，观察中途重开率及自然停止后可用率。
9bc050d1f82e|短答命中|两字地名未复用任何题干汉字，连续两次一致，额外原生段在首位重开。现有结果无法证明放大图改善了地名识别。|在地名任务中压缩同答后的额外预算，检查姓名和地名能否各自维持原严格分。
9e408877ee35|原生确认|与释义没有共同汉字的成语首答获计分，左下窗续推合法完成且复现原答，未触发额外打分。|固定两个短答，把左下局部替换为不含新信息的控制图，比较第三答一致性，避免把重复回答解释成视觉增益。
9f508166230e|短答命中|四字答复与释义部分重合。右中区域续推没有达到长度上限，而是极短自然停，未产生可独立判分的第三答。|比较原生模板的自停和达限比例，先检验短停修正，避免无依据增加最大长度。
a1f449851c34|短答命中|首答和另答在四字表达上达成一致，题干仅有一个共同汉字。左下视图后无重开，也没有耗尽前闭合。|对无重开却触顶的例子测试单项核验任务，检查能否在相同时间内返回完整可判候选。
a32adc314338|短答命中|题面明确四字，学生两路均合规命中。下中窗续推仅五个 token 就停下，没有通过闭合检查。|拆分合法短答和无结束标记的短停，统计各自可计分候选覆盖，不直接改动已命中的主答。
a8d3773038da|短答命中|罕见的左上窗选择稳定，但两轮续推均耗尽预算且无重开。仅靠原两路四字短答已命中。|对比强制选区与允许放弃局部图，记录左上窗触发率、合法闭合数和同答保持率。
ad06c6220c2d|原生确认|典故题能正确返回人物姓名，原生短答再次确认。它与另两道人名待审题形成对照，不能把全部人名失分归因为无法读取图像。|用同一情境分别询问动作和姓名，检查是否能随目标实体改变答案，确保姓名题的已有命中不丢。
b818a4365195|原生确认|四字短答没有复用题干用字。中央窗续推耗时较同类短确认长，合法闭合后仍与两次短答一致。|比较缩短确认步骤与保持完整预算的闭合率、定稿耗时和回退，不将更长的生成视为更强证据。
c4c28580e6d6|保留异文首答|两种短答共享两字且语义相近，首答能更直接对应图中两组载体及位置。原生续推无效，原先双序保留首答。|比较位置证据与纯释义匹配的分歧率，对未选近义表达另作盲审，避免为换词牺牲已有命中。
c6a399d76a4a|原生确认|谐音地名按指定两字输出且未直接复用题干用字。下中窗续推完成后复现原地名，未得到新的候选。|更换同音图示或互换顺序，检查地名拼接是否稳健，再决定是否需要较长确认步骤。
e0e96cfbab0b|短答命中|未明确要求字数，学生自然输出完整四字表达。下中窗续推没有重开却未在上限前闭合。|与同类三字待审对照惯用表达完整性，比较按短语结构复核与统一字数限制的误伤。
e69ceea5c48f|短答命中|带释义的四字任务两路直接命中，终答与题干无共同用字。下中区域续推未出现新开启标记，仍耗尽预算。|在释义可直接导向短答的样本上优先验证缩减双图开销，记录新增候选收益及提交前余量。
"""


if __name__=="__main__":
    build()
