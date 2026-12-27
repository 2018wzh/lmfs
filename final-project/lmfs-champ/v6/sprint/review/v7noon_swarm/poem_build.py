"""Read sanitized poem_scan output from stdin, cross-check the frozen atlas and build the per-ID review."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import gzip
import json
import re
import sys
import zipfile

HERE = Path(__file__).resolve().parent
FINAL = HERE.parents[1] / "final7"
TAGS = {"a": "z7ymbpick_a", "b": "z7ymbpick_b"}
NAMES = dict(direct="快答", forward2="再填", anchor0="首端锚点", anchor1="第二锚点",
             title0="首篇名", title1="第二篇名")


def validate(items):
    archive = FINAL / "atlas3.jsonl.gz"
    assert sha256(archive.read_bytes()).hexdigest() == "ef8069bbc78925ec441e495b1ccbc64bc747fd13d2f9345c99244e55b42693f8"
    with gzip.open(archive, "rt", encoding="utf8") as f:
        atlas = {(r["run"], r["id"]): r for r in map(json.loads, f)
                 if r["kind"] == "poem" and r["run"] in TAGS.values()}
    assert len(items) == 56 and len(atlas) == 112 and set(items) == set(NOTES)
    frozen = json.loads((FINAL / "FROZEN_NOON.json").read_bytes())
    report = json.loads((FINAL / "roundnoon_runs.json").read_bytes())["runs"]
    with zipfile.ZipFile(FINAL / "v7finalnoon_runtime.zip") as z:
        config = json.loads(z.read("runtime/candidate.json"))
    assert config["weights_sha256"] == frozen["weight"] and frozen["source"] == TAGS["a"]
    assert config["settings"]["V7_POEM_ALT"] == "1" and config["settings"]["V6_VERSE_MODE"] == "title"
    assert "V76_POEM" not in config["settings"]
    for side, tag in TAGS.items():
        assert report[tag]["seed"] == (6101 if side == "a" else 6102)
        for i, x in items.items():
            assert re.fullmatch("[0-9a-f]{12}", i)
            src, obs = atlas[tag, i], x[side]
            assert x["n"] == src["evidence"]["missing_chars"]
            assert obs["f"] == (src["fast"] == "correct") and obs["g"] == (src["final"] == "correct")
            assert obs["changed"] == src["changed"]
            assert obs["ms"] == src["final_ms"] and obs["fast_ms"] == src["fast_ms"]
            assert obs["nreq"] == src["calls_total"] and obs["cut"] == src["cut_total"]
            assert sum(obs["calls"].values()) == src["tokens_total"]
            assert obs["dec"] == src["evidence"].get("verify_decision", "suffix")
            assert src["last"] == ("poem_fast" if obs["dec"] == "suffix" else "verse_title")
            assert (src["first"] == "poem_fast") == (obs["fast_len"] == x["n"])
            assert all(t in NAMES for t in obs.get("chosen", []))
            assert all(t in NAMES for t in obs.get("rejected", []))
            assert (len(obs["calls"]) == 1) == any(e.get("outcome") == "valid_suffix" for e in src["events"])
            assert Counter(obs["calls"].values()) == Counter(c["tokens"] for c in src["calls"] if c.get("sent"))
        rs = [x[side] for x in items.values()]
        stats = dict(n=len(rs), fast=sum(r["f"] for r in rs), correct=sum(r["g"] for r in rs),
                     changed=sum(r["changed"] for r in rs), gain=sum(r["g"] and not r["f"] for r in rs),
                     regression=sum(r["f"] and not r["g"] for r in rs),
                     tokens=sum(sum(r["calls"].values()) for r in rs), calls=sum(r["nreq"] for r in rs),
                     truncated=sum(r["cut"] for r in rs))
        subject = report[tag]["subjects"]["poem"]
        assert all(subject[k] == v for k,v in stats.items())
        assert abs(sorted(r["ms"] for r in rs)[53] - subject["p95_ms"]) <= .006
        assert stats["correct"] == frozen["results"]["subject_avg"]["poem"]
        print(tag, stats, "decisions", dict(Counter(r["dec"] for r in rs)))


def evidence(x, side):
    r, n = x[side], x["n"]
    suffix = r["dec"] == "suffix"
    result = "得分" if r["g"] else "失分"
    elapsed = f"{r['ms']:.0f} 毫秒"
    if suffix:
        assert r["fast_len"] == n and not x["pre"] and x["same_final"]
        if side == "a":
            return (f"已知前文 {x['known']} 字，续写 {n} 字，实际 {r['calls']['direct']} token。"
                    f"字数吻合，直接提交，{elapsed}{result}。")
        return (f"同样续出 {n} 字。{r['blanks']} 个补句中有 {r['full_repeat']} 句与已知句完全相同，"
                f"未再生成或打分。与 A 同文，{elapsed}{result}。")
    direction = "前缺" if x["pre"] else "后缺"
    lead = (f"{direction} {n} 字，首答 {r['fast_len']} 字，"
            + ("再填同文。" if r["retry_equal"] else f"再填 {r['forward_len']} 字。"))
    chosen = "、".join("内部锚点" if s == "anchor1" and r["alt"] else NAMES[s] for s in r["chosen"])
    if "delta" in r:
        if r["delta"] < 0:
            how = f"两解相差 {r['disagree']} 字，{chosen}共识胜出，得分比另一解低 {-r['delta']:.4f}"
        else:
            how = f"两解相差 {r['disagree']} 字，选{chosen}，评分领先 {r['delta']:.4f}"
    else:
        how = f"唯一补文来自{chosen}"
    hits = [sum(y[0] == "fit" for k,y in r["fills"].items() if k.startswith(lane))
            for lane in ("anchor", "title")]
    titles = len(r["fills"]) - 2
    if side == "a":
        middle = f"片段对齐 {hits[0]}/2，篇名全文对齐 {hits[1]}/{titles}。"
    else:
        name_note = {"different":"篇名分歧", "same":"两次猜名相同", "same_tail":"末级篇名相同，分类不同"}[r["names"]]
        middle = (f"{name_note}，{len(r['fills'])} 次全文回忆中 {sum(hits)} 次对齐。"
                  if sum(hits) else f"{name_note}，全文与已知区最长连续重合 {max(y[2] for y in r['fills'].values())}/{x['known']} 字，均未对齐。")
    return f"{lead}{middle}{how}。{elapsed}{result}。"


# The comments below are post-hoc annotations of these frozen IDs. No ID enters an inference policy.
NOTES = {
    "06649f235113": ("锚点同错", "两轮两种片段都引出同一份 81 字正文，分别复现了同一失败。已知区有 32 字，四份回忆最长只重合 3 字。快答与再填也同错，始终没有第二候选。", "在两锚同文又不含提示时改用末端片段，检查能否首次得到覆盖全部 32 个已知字的窗口。"),
    "1002912bd526": ("锚点印证", "只有首端锚点覆盖全部 24 个已知字，快答和再填已给出同一获分补文。两个篇名未增加候选。", "保留首端锚点，移除第二篇名回忆后核对这道长前缺的候选和耗时。"),
    "15397333e838": ("只复述已知区", "首锚点两轮只复述 16 个已知字，前方没有可取的 32 字。A 再填多 4 字，B 再填与错答相同。其余全文最多连续重合 1 字。", "识别只回显已知片段的回复，换末端线索要求补出紧邻前句，检查是否能扩展到完整缺区。"),
    "15821d330ca3": ("后缺直返失分", "两轮 48 字错答完全相同。按已知区的六句宽度分两段，对应位置两句相同，四句各差一字。12 个补句中 4 句复用已知句、另 8 句各与某个已知句差一字。存在重章串句可能，缺少定位错字的证据。", "对高度近似的后缺启动一次独立片段回忆，逐句核对变字。同时用同样近似且已答对的题检查误改。"),
    "1a36c7678468": ("后缺近句保留", "两组各五句的补文有两对原样重复，也有两对仅改一字。直接续写已得分，重复并不等于错章。", "以此题检查重章检测器是否只触发验证，不直接替换重复句。"),
    "1d97caa9fa59": ("已知区边界不足", "两个片段回忆都包含已知区，却都没有留下足够的相邻前文。两次直接补写一致且正确。", "对相同回忆正文去重，验证边界不足时不会用回显填空。"),
    "27a200fd4a49": ("后缺近句保留", "没有整句照抄，但八个补句中六句可在已知区找到等长且仅差一字的句子。两轮都保留了差异。", "在训练侧构造单字变化对照，测按位置复制是否损害这种近句续写。"),
    "2eb9aaeff0ab": ("后缺直返得分", "补文与已知区最长连续重合仅 1 字，补文内部另有一处整句重复。句内重复和照抄前文在这里可以区分。", "单列补文内部重复和跨区复用，验证低重合续写是否仍保持一次请求。"),
    "2f4bcaa726e2": ("篇名去重", "两次猜名相同，去重后只背一次，未能对齐。一个锚点长度不足，另一个缺少相邻前文。快答和再填同文得分。", "保留篇名去重，检查只发一次全文请求时是否仍完整记录两个篇名来源。"),
    "31493342b24a": ("共识纠正", "快答和再填同错。首端锚点与首篇名返回相同全文，所得补文和快答有 4 字差异。两轮共识都推翻了分数排序并救回。", "用固定候选分别按原分数和共识选解，核对取消共识后会丢掉这道题。"),
    "35f265005535": ("重排保住首答", "首锚点的缺字段与获分文本相同，但可见区有一字不符。A 再填也只差一字，微弱分差保住正确快答。B 再填已与快答相同。", "注入相同位置的单字扰动，检查是否能保留双向打分，避免靠宽松对齐强改。"),
    "38e994ae8e7c": ("已知区边界不足", "补句一半可在已知区原样找到。首锚点出现了全部 17 个可见字，却未覆盖足量前文，两个篇名全文都太短。", "复查回忆窗口在左端的剩余长度，确认短正文不会被截取拼补。"),
    "438a0a7159e3": ("锚点评分纠正", "两次正序补写一致但错误，只有首端锚点生成另一解。两解仅 4 字不同，双向评分以约 0.056 的小优势救回。", "检查新增改答阈值是否挡住这次小分差纠正，同时测单字误改率。"),
    "4551602bb33e": ("后缺近句保留", "八个补句里四句与已知句相同，另四句可找到一字变体。与失分后缺同有重章特征，但两轮续写都对。", "将其作为重章复核的保护样本，要求增加验证后原有 46 字补文不丢分。"),
    "4bbbbe37fdae": ("篇名补救", "首答两次都超出 2 字，首锚点只返回已知片段。A 只靠第一篇名得到合法解，B 的再填也得到同一解。", "保留第一篇名背诵，分别统计取消第二篇名和取消全部篇名时的合法解覆盖。"),
    "4bc8d972649c": ("后缺近句保留", "四个补句与已知区完全相同，但补文两段的其余句子有多字变化。直接续写保住这些变化。", "对重复和非重复句分别做遮挡检验，检查能否避免整段复制。"),
    "4c765e304d8b": ("后缺直返得分", "两组四句中只有一对完全重合，其余三对在相同位置均有明显差异。两轮都能直接续完。", "用同样四句分组的训练样本测试，把单句复用误扩展到整组的次数单列。"),
    "500626725f0d": ("后缺近句保留", "八个补句均与某个已知句仅差一字，没有整句复用。两段对应四句也各差一字，仍然两轮全对。", "让重章复核保留每句变字，检查近似匹配是否错误抹平差异。"),
    "52f0324d165a": ("后缺长度补救", "唯一进入联合复核的后缺。快答两次多 4 字，首锚点和首篇名均完整覆盖 15 个已知字并支持同一解。第二篇名各生成 240 token，未对齐。", "保留后缺长度失配时的复核，省去第二正文回忆，检查延迟与获分补文能否同时保持。"),
    "63099492e04a": ("长前缺直接补写", "14 个补句中 7 句与已知句相同。两个锚点和第一篇名生成的正文都比所需窗口短，直接补写仍能命中。", "按长度分组检查短回忆的占比，避免把未达窗口长度的正文纳入投票。"),
    "7020abc8fd1b": ("共识保留", "两组各六句的补文有三对不变、三对各差一字。首锚点和首篇名共同印证快答，第二路各自长度不足。", "测试在首端回忆与篇名重合后停止剩余回忆，记录是否节省请求且保持候选。"),
    "71400585827c": ("片段定位失败", "内部锚点与首篇名两轮都生成同一份 63 字正文。四份回忆各与 16 字可见区最多连续重合 1 字，最佳窗口也至少错 14 字。两次直接补写同错，评分无从选择。", "保留内部锚点并补试可见区末端，检查是否能召回第二种合法前文，禁止给未对齐同文加票。"),
    "719e52131733": ("长后缺直返", "续写比可见区多 30 字。两个补句组的对应位置差别很大，全文最长连续复用仅 1 字，首答仍稳定得分。", "检查低重合长续写在新策略下能否维持一次生成，避免靠复用率删掉正确补文。"),
    "7349ebaaacd3": ("前缺直接补写", "第二锚点最多连续重合 8 字，尚不足以定位完整 35 字已知区。其余回忆也没有可用窗口。", "分别记录片段命中与全部已知区命中，检查只命中提示时是否仍保留快答。"),
    "769e3d173f6e": ("共识保留", "快答、再填、首锚点和首篇名都给出同一补文。两个全文来源只形成一个候选，无需分数裁决。", "检查相同正文去重后仍保留两种来源标记，并避免重复打分。"),
    "7ca4f7e372a9": ("锚点印证", "补文与可见区没有共同汉字，第二锚点仍完整覆盖了已知区并支持快答。只有按可见位置对齐才能识别这份支持。", "核对内部片段替换的作用，比较只用首端片段时的合法来源覆盖。"),
    "7cfe324e63f3": ("同名正文重合", "两个推断篇名末级相同、上级分类不同，却和首端锚点得到同一份规范化正文。同一补文出现多次，没有生成竞争解。", "对正文相同的两个篇名输出只保留一份，确认跨路共识仍成立。"),
    "7d044a82c9a8": ("后缺近句保留", "十二个补句中八句原样复用，另四句各有一字近句。重合度比失分后缺高，两轮却均正确。", "用它检验重复率阈值的误报，是否改答还须独立正文证据。"),
    "8543c60e1a04": ("共识保留", "可见区仅 23 字，首端和首篇名都还原了相同全文。两个次级回忆均过短，未形成冲突。", "在长短句混排的训练样本上保留真实缺字总数，检查能否缩减无效次级回忆。"),
    "892c6e05e9dd": ("重排保住首答", "首端锚点能对齐全部已知字，但取出的 33 字与得分快答逐位全部不同。双向打分两轮都否决了该锚点。", "用可见区完全匹配却缺文不同的对照，确认单个锚点不能强制覆盖快答。"),
    "8d7346e5e247": ("后缺近句保留", "六个补句中两句与已知句相同，其余四句各有一字变体。两轮均未把近句写成完全重复。", "以短篇重章样本检查新验证器是否误改两处变化句。"),
    "9199fbb73f9f": ("后缺直返得分", "已知区和缺区均为 32 字，只有一个补句完全复用已知句。等长两区并不意味着内容可以对拷。", "测试对等长区块直接复制的反例，保护快答原有差异。"),
    "926f2ec9f1b8": ("后缺内部重复", "补文内部有三处重复，和已知句却没有整句重合。两轮都直接答对。", "将补文自身的重复与跨章复用分开计数，检查错误拦截率。"),
    "93227f62d00d": ("后缺近句保留", "八个补句里四句能找到差一字的已知句，但没有完全相同的整句。快答没有被机械复制限制。", "用句长相同而内容不同的样本验证近句筛选，避免对差异位置硬替换。"),
    "9df07f5ba545": ("失配后单解", "首答两次均多 1 字。再填是唯一合法解，两轮补文逐位 32 处都不同且均错。四份全文最多与已知区连续重合 2 字，无法靠现有排序挽回。", "在首答失配、唯一解只来自再填时，将现有定长约束提前到独立补写，比较同预算内的新增合法解和得分。"),
    "a30be7c60028": ("后缺直返得分", "八个补句只有一个与已知区完全相同，补文两段彼此也没有对应的相同句。两轮都用一次生成完成。", "用此例核对不规则可见长度下的缺字还原，防止按整行长度误裁。"),
    "a42eda1b5283": ("后缺近句保留", "十二个补句中六句与已知句相同，其余未表现为一字近句。重复和变化同时存在。", "检查新策略能否区分整句沿用和多字变化，不按固定字位补齐。"),
    "aaee590e7235": ("同名正文重合", "末级篇名相同的两次全文都和首锚点重合。内部锚点两轮输出有变化，却都没有产生新解。", "仅保留首篇名时复验短前缺，检查全文结果及共识是否不变。"),
    "b1a88ed83e57": ("后缺直返得分", "已知区与缺区等长，两句复用已知句，补文内部没有整句重复。首答原样提交得分。", "对同长度但复用比例不同的后缺做保护回放，检查新增复核是否产生误改。"),
    "b4af5451a09d": ("前缺直接补写", "内部片段回忆能连续复现 12 个已知字，但全文长度不足。没有其他锚点或篇名提供合法补文。", "检验部分连续命中时保留原答的策略，拒绝把短片段当完整对齐。"),
    "b71190c65ba7": ("篇名印证", "首锚点含有整段获分缺字串，却没有足够的窗口容纳完整已知区。首篇名能完整对齐，快答本已正确。", "比较完整对齐与只找缺字子串，确认放宽窗口在此题没有新增得分。"),
    "b9ab3476dd84": ("后缺近句保留", "十二个补句有十句各与某个已知句差一字，另两句完全相同。与失分后缺同为 48 字，实际两轮都答对。", "作为失分后缺的同长度对照，若二次核验改坏此题就停止扩大。"),
    "be0fceb17c24": ("长后缺直返", "本批最长缺区为 64 字。补文内有六处整句复用，两个八句组只有两个对应位置发生变化。长答和高重复并未妨碍得分。", "回放最长缺区，检查按汉字拼接、生成上限及重复保护，不能仅按重复比例拒答。"),
    "c16ffc03dd14": ("后缺近句保留", "十二个补句中八个原样复用已知句。两个六句组仍有两对不同，首答两轮均保留变化。", "检查能否保留重章中多字变化的句子，避免把相同位置一律锁定。"),
    "c48b9d17d1db": ("后缺近句保留", "两组各五句，只有一对不变。补文中七句可在可见区找到一字近句，直接续写保持正确。", "在长短句混排时按标点分段，复核五句一组的对齐是否正确。"),
    "c6df8e683a37": ("后缺直返得分", "已知区只有四句，补文八句中三句原样复用。前后两个补句组的复用数量不同。", "对照两组对应位置的变化，验证不会误用第一组的复制规则约束后一组。"),
    "c81acd5e934e": ("共识保留", "本批最短缺区为 16 字。两个锚点和第一篇名均生成相同全文，只有一个合法解。", "在短缺区提前合并相同全文，检查分支计票是否仍按来源类型计算。"),
    "d2890841e7df": ("锚点评分纠正", "快答和再填同错。首端锚点只生成 16 字，第二个内部锚点独自提出另一解，两解有 31 处不同，评分两轮都选对。", "在相同预算下保留内部片段并试验补充末端片段，不能用末端直接替掉内部。"),
    "d3502aeb1649": ("后缺直返得分", "续写和可见区各 36 字，仅两句与已知区完全相同。无需额外全文请求，两轮结果一致。", "验证等长区块的补写边界，检查新增对齐流程是否无谓增加调用。"),
    "d43c09161ab4": ("后缺近句保留", "同为 30 字后缺，首答长度正确，四个补句复用已知句。与需要长度修复的同类题形成对照。", "比较与长度失配样本的触发差异，确认字数正确时不会重复发起三路修复。"),
    "d8d1052a7b37": ("长后缺直返", "可见区十句，缺区十三句，无法按整组一一对应。直接补写保留了不对称的句数。", "用非整倍数句长样本核验重章检测的退出条件，防止强切等长段。"),
    "db4eeb9b609f": ("后缺直返得分", "补文两组相同位置的句子都有明显差异，只有一句与已知区完全相同。两轮续写均稳定。", "检查多字变化时是否仍以自由补写为主，避免仅使用近句替换。"),
    "dea7fb3d8165": ("锚点印证", "首锚点完整支持快答，其他三次全文都未覆盖已知区。直接补写与再填同文且正确。", "保留首锚点作为位置核验，对比减少第二篇名请求后的合法解数量。"),
    "ed3b5aeb185a": ("锚点印证", "内部锚点虽连续重合 11 个已知字，但长度不足。只有首端能与全部 12 个已知字对齐，并与快答一致。", "测试部分匹配的拒收规则，确保不会用缺失边界的窗口覆盖唯一合法解。"),
    "f24d22f02670": ("长前缺直接补写", "八个补句都能找到只差一字的已知句。四份完整回忆没有一个形成合法窗口，正序补写仍两轮答对。", "比较按位置抄写与保留直答，核对一字变化在长前缺上的损失。"),
    "fcfcec4fd592": ("长后缺直返", "两组六句在相同位置均相差四字，只有首组与可见区有两句对应相同。快答没有把两组混为一组。", "对长后缺分组检查复用假设，变化明显时不得强行以邻句替代。"),
}


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    data = json.load(sys.stdin)
    validate(data)
    judge = {i: r for i, r in json.loads((HERE / "verified.json").read_bytes()).items() if r["k"] == "poem"}
    assert judge.keys() == data.keys()
    doc = {}
    for key, item in sorted(data.items()):
        cause, diagnosis, intervention = NOTES[key]
        audit = judge[key]
        assert all(audit[k] == item[k] for k in ("same_fast", "same_final"))
        diff = [audit[s].get("verse_diff") for s in ("a", "b")]
        assert all((d is None) == bool(item[s]["g"]) for d, s in zip(diff, ("a", "b")))
        if any(diff):
            assert all(isinstance(d,int) and 1 <= d <= item["n"] for d in diff)
            diagnosis += (f"独立事后核验中，归一化等长比较的错位数为 A 轮 {diff[0]} 处、B 轮 {diff[1]} 处。")
        doc[key] = dict(cause=cause, a=evidence(item, "a"), b=evidence(item, "b"),
                        diagnosis=diagnosis, next=intervention)
    payload = (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode()
    path = HERE / "poem.json"
    if "--check" in sys.argv:
        assert path.read_bytes() == payload
    else:
        path.write_bytes(payload)
    print("verified", len(doc), sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
