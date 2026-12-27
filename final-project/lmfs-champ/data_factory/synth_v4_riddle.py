"""V4 Zero-Leakage Self-Verified Chinese Riddle Data Factory.

Categories: 脑筋急转弯, 字谜, 歇后语, 成语/物谜
Pure-text concurrency MAX_WORKERS=4 on RTX3090x2.
Strictly excludes ALL bank52_exclusion_hashes.json (riddle_prompts, riddle_answers, exact_prompts).
Runs a blind self-verification pass (temperature=0.0, prompt ONLY) and keeps only exact matches.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

_PUNCT_RE = re.compile(r"[\s\u3000，。！？、；：（）()\[\]{}\"'“”‘’《》〈〉【】·…—\-_.,!?;:/\\|]+")
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)

CATEGORIES: list[tuple[str, str, str]] = [
    (
        "脑筋急转弯",
        "脑筋急转弯",
        "设计巧妙、幽默、出其不意但逻辑成立的中文脑筋急转弯。谜底 1-8 个汉字，不能太冷门。",
    ),
    (
        "字谜",
        "字谜",
        "设计经典、结构清晰的中文拆字/会意字谜（如描述偏旁部首组合、增减笔画、谐音等）。谜底必须是 1 个常见汉字。",
    ),
    (
        "歇后语",
        "歇后语",
        "出经典常见的中国歇后语前半句（不要给出后半句），谜底为规范的后半句（2-8个汉字，不带解释）。",
    ),
    (
        "成语物谜",
        "猜谜语",
        "设计经典的中文物谜/成语谜（用形象比喻描述日常事物、动物、植物、自然现象或四字成语）。谜底 1-4 个常见汉字。",
    ),
]

GEN_SYSTEM = (
    "你是中文谜题创作专家。只输出合法的 JSON 对象，不要 markdown 代码块外的任何解释。"
)

GEN_USER_TMPL = """请一次创作 {batch_size} 道彼此完全不同、经典或巧妙、答案唯一的中文【{category}】。
要求：{hint}
主题灵感关键词：{topic}（尽量多样化，避免重复常见陈词滥调）

格式要求：
1. 每道题包含 `question`（题面，简短清晰，不含答案，不写“谜底是……”）和 `answer`（简短标准谜底，1-8 个汉字，不含标点、括号或解释）。
2. 歇后语的 `question` 格式为“歇后语：……——”（不写后半句），`answer` 为规范后半句。
3. 字谜的 `question` 不要直接包含谜底汉字。
4. 只返回一个 JSON 对象：
{{"items": [{{"question": "...", "answer": "..."}}]}}"""

TOPICS = [
    "日常生活", "校园课堂", "厨房食物", "动物昆虫", "植物水果", "天气季节",
    "交通工具", "身体部位", "数字时间", "文具书本", "节日民俗", "自然山水",
    "家庭人物", "工作职业", "运动游戏", "家电工具", "历史典故", "颜色形状",
    "音乐艺术", "城市乡村", "旅行见闻", "科技数码", "海洋鱼类", "鸟类飞禽",
]

VERIFY_SYSTEM = "你是一个中文猜谜高手。只输出谜底本身（简短的1-8个汉字），不要标点、引号或任何解释。"


def norm_text(s: str) -> str:
    return _PUNCT_RE.sub("", str(s or "")).strip().lower()


def norm_sha256(s: str) -> str:
    return hashlib.sha256(norm_text(s).encode("utf-8")).hexdigest()


def strip_think(s: str) -> str:
    return _THINK_RE.sub("", s or "").strip()


def extract_json_obj(text: str) -> dict[str, Any]:
    s = strip_think(text)
    m = re.search(r"```(?:json)?\s*\r?\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    if s.startswith("{"):
        return json.loads(s)
    i = s.find("{")
    j = s.rfind("}")
    if i != -1 and j > i:
        return json.loads(s[i : j + 1])
    raise ValueError("no_json")


def clean_answer(ans: str) -> str:
    s = strip_think(ans)
    s = re.sub(r"^(?:谜底|答案)[:：]?\s*", "", s)
    s = s.strip(" \t\r\n。！？.!?,，、；;：:\"'“”‘’（）()【】[]")
    s = s.split("\n")[0].strip()
    return s


def build_prompt(category: str, question: str) -> str:
    q = question.strip()
    q = re.sub(r"^(?:脑筋急转弯|字谜|歇后语|猜谜语|谜语)[:：]\s*", "", q).strip()
    if category == "脑筋急转弯":
        return f"[RIDDLE]\n脑筋急转弯：{q} 只写一个简短的谜底，不解释。"
    if category == "字谜":
        return f"[RIDDLE]\n字谜：{q} 只写一个汉字谜底，不解释。"
    if category == "歇后语":
        if not q.endswith(("——", "—", "-")):
            q = q.rstrip("，。！？ ") + "——"
        return f"[RIDDLE]\n歇后语：{q} 只写后半句谜底，不解释。"
    return f"[RIDDLE]\n猜谜语：{q} 只写一个简短的谜底，不解释。"


def is_valid_answer(ans: str, category: str) -> bool:
    if not ans:
        return False
    if re.search(r"[（()）\[\]{}，。！？、；：:\n\r]", ans):
        return False
    n = len(ans)
    if category == "字谜":
        return n == 1 and "\u4e00" <= ans <= "\u9fff"
    return 1 <= n <= 8


class QClient:
    def __init__(self, base_url: str, model: str, concurrency: int = 4, timeout_s: float = 90.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._sem = asyncio.Semaphore(max(1, min(concurrency, 4)))
        self.timeout_s = timeout_s

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    async def complete(
        self, system_prompt: str, user_prompt: str, *, temperature: float = 0.85, max_tokens: int = 900
    ) -> str:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        async with self._sem:
            resp = await asyncio.to_thread(self._post, body)
        return resp["choices"][0]["message"].get("content") or ""


async def run_factory(
    *,
    target_count: int,
    wall_time_s: float,
    base_url: str,
    model: str,
    concurrency: int,
    exclusion_json: Path | None,
    output_path: Path,
    stats_path: Path | None,
    seed: int,
) -> dict[str, Any]:
    excl_exact: set[str] = set()
    excl_prompts: set[str] = set()
    excl_answers: set[str] = set()
    if exclusion_json and exclusion_json.exists():
        data = json.loads(exclusion_json.read_text(encoding="utf-8"))
        excl_exact = set(data.get("exact_prompts", []))
        excl_prompts = set(data.get("riddle_prompts", []))
        excl_answers = set(data.get("riddle_answers", []))

    client = QClient(base_url, model, concurrency=concurrency)
    rng = random.Random(seed)
    t0 = time.perf_counter()
    deadline = t0 + wall_time_s

    seen_prompts: set[str] = set()
    seen_answers: set[str] = set()
    accepted: list[dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()
    rejects: Counter[str] = Counter()
    candidates_generated = 0
    verified_calls = 0
    leak_hits = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_fh = output_path.open("w", encoding="utf-8")
    lock = asyncio.Lock()
    batch_idx = 0

    async def worker() -> None:
        nonlocal batch_idx, candidates_generated, verified_calls, leak_hits
        while True:
            async with lock:
                if len(accepted) >= target_count or time.perf_counter() >= deadline:
                    return
                idx = batch_idx
                batch_idx += 1
                category, _, hint = CATEGORIES[idx % len(CATEGORIES)]
                topic = rng.choice(TOPICS)

            # Step A: generate candidate batch
            try:
                raw = await client.complete(
                    GEN_SYSTEM,
                    GEN_USER_TMPL.format(
                        batch_size=12, category=category, hint=hint, topic=topic
                    ),
                    temperature=0.9,
                    max_tokens=1100,
                )
                obj = extract_json_obj(raw)
                items = obj.get("items", [])
                if not isinstance(items, list):
                    continue
            except Exception as exc:
                async with lock:
                    rejects[f"gen_err:{type(exc).__name__}"] += 1
                continue

            # Filter candidates against format + bank52 + local dedup
            to_verify: list[tuple[str, str, str, str]] = []
            async with lock:
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    q = str(it.get("question", "")).strip()
                    a = clean_answer(str(it.get("answer", "")))
                    candidates_generated += 1
                    if len(q) < 4 or not is_valid_answer(a, category):
                        rejects["bad_format"] += 1
                        continue
                    if category == "字谜" and a in q:
                        rejects["char_in_question"] += 1
                        continue
                    prompt = build_prompt(category, q)
                    nq = norm_text(q)
                    na = norm_text(a)
                    np_full = norm_text(prompt)
                    if (
                        norm_sha256(prompt) in excl_exact
                        or nq in excl_prompts
                        or np_full in excl_prompts
                        or na in excl_answers
                    ):
                        leak_hits += 1
                        rejects["bank52_leak"] += 1
                        continue
                    if nq in seen_prompts or na in seen_answers:
                        rejects["duplicate"] += 1
                        continue
                    seen_prompts.add(nq)
                    seen_answers.add(na)
                    to_verify.append((category, q, a, prompt))

            # Step B: blind self-verification (temperature=0.0, seeing ONLY the question prompt)
            for category, q, target_ans, prompt in to_verify:
                if time.perf_counter() >= deadline:
                    return
                async with lock:
                    if len(accepted) >= target_count:
                        return
                user_q = prompt.split("\n", 1)[1] if "\n" in prompt else prompt
                try:
                    pred_raw = await client.complete(
                        VERIFY_SYSTEM, user_q, temperature=0.0, max_tokens=48
                    )
                    pred = clean_answer(pred_raw)
                except Exception as exc:
                    async with lock:
                        rejects[f"verify_err:{type(exc).__name__}"] += 1
                    continue

                async with lock:
                    verified_calls += 1
                    if norm_text(pred) != norm_text(target_ans):
                        rejects["blind_mismatch"] += 1
                        continue
                    if len(accepted) >= target_count:
                        return
                    rec = {
                        "id": f"v4_riddle_{len(accepted):05d}",
                        "kind": "riddle",
                        "prefix": "[RIDDLE]",
                        "image": "",
                        "prompt": prompt,
                        "target": target_ans,
                        "meta": {
                            "source": "v4_riddle_self_verified",
                            "category": category,
                            "topic": topic,
                            "blind_pred": pred,
                            "verified": True,
                        },
                    }
                    accepted.append(rec)
                    cat_counts[category] += 1
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    if len(accepted) % 25 == 0 or len(accepted) == target_count:
                        el = time.perf_counter() - t0
                        print(
                            f"[V4-RIDDLE] accepted={len(accepted)}/{target_count} "
                            f"gen={candidates_generated} ver={verified_calls} "
                            f"pass={len(accepted)/max(1,verified_calls):.2%} "
                            f"leak={leak_hits} elapsed={el:.0f}s",
                            flush=True,
                        )

    try:
        await asyncio.gather(*[asyncio.create_task(worker()) for _ in range(concurrency)])
    finally:
        out_fh.close()

    elapsed_s = time.perf_counter() - t0
    stats = {
        "factory": "synth_v4_riddle",
        "target_count": target_count,
        "accepted": len(accepted),
        "candidates_generated": candidates_generated,
        "verified_calls": verified_calls,
        "blind_verify_pass_rate": round(len(accepted) / max(1, verified_calls), 4),
        "bank52_leakage_hits_filtered": leak_hits,
        "elapsed_s": round(elapsed_s, 2),
        "rows_per_min": round(len(accepted) / max(elapsed_s / 60.0, 1e-6), 2),
        "category_counts": dict(sorted(cat_counts.items())),
        "reject_reasons": dict(sorted(rejects.items())),
        "output": str(output_path),
    }
    if stats_path:
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-count", type=int, default=550)
    ap.add_argument("--wall-time-s", type=float, default=480.0)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--exclusion-json", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stats-out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    stats = asyncio.run(
        run_factory(
            target_count=args.target_count,
            wall_time_s=args.wall_time_s,
            base_url=args.base_url,
            model=args.model,
            concurrency=args.concurrency,
            exclusion_json=args.exclusion_json,
            output_path=args.output,
            stats_path=args.stats_out,
            seed=args.seed,
        )
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
