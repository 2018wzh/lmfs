from w4gate import *

reviewed = {
    "riddle.gate_order.004",
    "code_extra_forest_tolls_flat_low_median",
    "math_extra_skill_team_016a",
    "math_prefix_flip_011a",
    "math_extra_heat_balance_001a",
}
with (S / "ecnu_reviewed.jsonl").open("w", encoding="utf8") as f:
    for j in rows(S / "ecnu_candidates.jsonl"):
        if j["id"] not in reviewed:
            continue
        if j["kind"] == "code":
            j["solution"] += (
                "第一例没有边，返回0。第二例仅边1–2，费用1。第三例选3–4、4–5及一条1–3，两个自环均跳过，0和2孤立。费用排序为[1,1,2]，下中位数为1。"
            )
        if j["id"] == "math_prefix_flip_011a":
            j["solution"] = (
                "白为0、蓝为1，初始0111010101，右侧补一个固定的0。翻转长度i的前缀只改变第i与第i+1位是否相同。初始不同的边界为1、4、5、6、7、8、9、10，每个都必须翻转奇数次，因此至少8次。各翻一次后所有位都与右端固定的0相同，故8次可达。"
            )
        if not safe(j["kind"], j["prompt"], j["answer"], j["image"]) or not safe(
            j["kind"], j["solution"], j["answer"]
        ):
            raise ValueError()
        j["verification"] = "pilot_answer_and_steps_reviewed"
        print(dump(j), file=f)
