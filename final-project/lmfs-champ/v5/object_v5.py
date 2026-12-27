"""W9-H1b: Resumable 3090 (qwen4-35b-a3b) 20Q V3 data factory.

Strict compliance:
- Hard asyncio.Semaphore(2) concurrency limit against resident QEngine.
- Fail-closed Forbidden Set:
    object_facts_train.json (336 + aliases)
    U UNSEEN_TARGETS_12 (real Stage 1 12 + aliases)
    U unseen_targets_48.json (48 + aliases)
- Strict Private Judge / Public Teacher isolation:
    Public Teacher sees ONLY format_object_public_context(official_public_prompt, ...).
    NEVER sees target name, definition, or aliases.
- Exact production prompt alignment via ObjectPolicy._ask_prompt / _guess_prompt.
- Checkpoints every 10 games to <out_dir>/{object_ask.jsonl, object_guess.jsonl, progress.json}
  and writes <out_dir>/w9h1b_object_factory_audit.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import prompt_protocol as pp
from experiments.object20.run_student_gate4 import COARSEN_CATEGORY, build_official_public_prompt
from harness.object_policy import ObjectPolicy, format_object_public_context
from train.build_v3_dataset import (
    assert_unseen_target_sets_disjoint,
    get_unseen_12_primary_set,
    get_unseen_12_target_set,
    load_object_target_set,
    norm_text,
    _parse_object_targets_json,
)

CATEGORIES_12: tuple[str, ...] = (
    "动物",
    "植物",
    "食品",
    "日常用品",
    "家居用品",
    "文教用品",
    "乐器",
    "体育项目",
    "交通工具",
    "建筑与地标",
    "职业",
    "天体与气象",
)


def build_forbidden_set(object_train_path: Path, unseen_48_path: Path) -> tuple[set[str], dict[str, int]]:
    """Build fail-closed forbidden target set (train 336 + unseen 12 + unseen 48 + all aliases)."""
    train_all = load_object_target_set(object_train_path)
    unseen_12_primary = get_unseen_12_primary_set()
    unseen_12_all = get_unseen_12_target_set()
    unseen_48_all, unseen_48_primary = _parse_object_targets_json(unseen_48_path)
    assert_unseen_target_sets_disjoint(unseen_12_primary, unseen_48_primary)

    forbidden = train_all | unseen_12_all | unseen_48_all
    if not forbidden:
        raise ValueError("Forbidden set is empty (fail-closed)")
    return forbidden, {
        "object_train_all": len(train_all),
        "unseen_12_primary": len(unseen_12_primary),
        "unseen_12_all": len(unseen_12_all),
        "unseen_48_primary": len(unseen_48_primary),
        "unseen_48_all": len(unseen_48_all),
        "forbidden_total": len(forbidden),
    }


def _entity_overlaps_forbidden(name: str, aliases: list[str], forbidden: set[str]) -> bool:
    for nm in [name, *aliases]:
        nn = norm_text(nm)
        if not nn or nn in forbidden:
            return True
    return False


class QEngineClient:
    """OpenAI-compatible async chat client with strict Semaphore(2) ceiling."""

    def __init__(self, endpoint: str, model: str = "qwen4-35b-a3b", max_concurrency: int = 2) -> None:
        if max_concurrency > 2:
            raise ValueError(f"QEngine concurrency MUST be <= 2, got {max_concurrency}")
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.sem = asyncio.Semaphore(max_concurrency)
        self.requests = 0
        self.errors = 0
        self.active = 0
        self.max_active = 0

    def resolve_model(self) -> str:
        req = urllib.request.Request(f"{self.endpoint}/models")
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.load(resp)
        models = payload.get("data") or []
        if models:
            self.model = str(models[0]["id"])
        return self.model

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        url = f"{self.endpoint}/chat/completions"

        def _req() -> str:
            req = urllib.request.Request(
                url,
                json.dumps(body, ensure_ascii=False).encode("utf-8"),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.load(resp)
            return str(data["choices"][0]["message"]["content"] or "").strip()

        async with self.sem:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                last_exc: Exception | None = None
                for attempt in range(4):
                    self.requests += 1
                    try:
                        return await asyncio.to_thread(_req)
                    except Exception as exc:
                        self.errors += 1
                        last_exc = exc
                        if attempt < 3:
                            await asyncio.sleep(1.5 * (attempt + 1))
                assert last_exc is not None
                raise last_exc
            finally:
                self.active -= 1


def _extract_json_payload(raw: str) -> Any:
    s = (raw or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        i = s.find(open_ch)
        j = s.rfind(close_ch)
        if i != -1 and j != -1 and j > i:
            try:
                return json.loads(s[i : j + 1])
            except Exception:
                continue
    return None


def _clean_single_question(q: str) -> str:
    s = (q or "").strip().splitlines()[0].strip() if (q or "").strip() else ""
    s = re.sub(r"^(?:问题|提问|问|Q)[:：]\s*", "", s).strip()
    s = s.strip("「」『』“”\"'`")
    if s and not s.endswith(("？", "?")):
        s += "？"
    return s


def _is_valid_single_question(q: str, target_name: str, aliases: list[str], asked_norm: set[str]) -> bool:
    if not q or len(q) < 4 or len(q) > 48:
        return False
    if not q.endswith(("？", "?")):
        return False
    # Reject compound multi-question strings
    if q.count("？") + q.count("?") != 1:
        return False
    nq = norm_text(q)
    if not nq or nq in asked_norm:
        return False
    for nm in [target_name, *aliases]:
        nn = norm_text(nm)
        if (nm and nm in q) or (nn and len(nn) >= 2 and nn in nq):
            return False
    return True


def _classify_ask_sub_bucket(
    turn: int,
    opponent_mode: str,
    turns: list[dict[str, Any]],
) -> str:
    no_streak = 0
    for t in reversed(turns):
        if t.get("action") == "ask" and t.get("verdict") == "no":
            no_streak += 1
        elif t.get("action") == "ask" and t.get("verdict") == "yes":
            break
    if no_streak >= 3:
        return "multi_no_pivot"
    if opponent_mode == "guesser" and turn >= 3:
        return "guesser_battle"
    if turn <= 4:
        return "opening"
    return "midgame"


def _load_jsonl_if_exists(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


async def generate_entity_pool(
    client: QEngineClient,
    *,
    out_path: Path,
    forbidden: set[str],
    min_entities: int = 1100,
    batch_size: int = 25,
    max_entities: int | None = None,
) -> list[dict[str, Any]]:
    existing = _load_jsonl_if_exists(out_path)
    entities: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    for e in existing:
        nn = norm_text(str(e.get("name") or ""))
        if nn and nn not in seen_norm and not _entity_overlaps_forbidden(e["name"], e.get("aliases") or [], forbidden):
            seen_norm.add(nn)
            entities.append(e)

    target_total = min_entities if max_entities is None else min(min_entities, max_entities)
    if len(entities) >= target_total:
        return entities

    per_cat_target = max(1, (target_total + len(CATEGORIES_12) - 1) // len(CATEGORIES_12))
    cat_counts: Counter[str] = Counter(str(e.get("category")) for e in entities)

    SUB_THEME_HINTS: tuple[str, ...] = (
        "优先覆盖日常生活中常见但尚未列出的具体事物。",
        "优先覆盖中国传统、校园、户外或工坊场景中的具体事物。",
        "优先覆盖专业领域、博物馆、厨房或运动场馆中大众熟知的具体事物。",
        "优先覆盖小型、便携、非电子或细分品类的具体事物。",
        "优先覆盖大型、自然界常见、历史悠久或现代科技相关的具体事物。",
        "优先覆盖颜色/材质/用途各不相同、适合20问猜物的具体事物。",
    )
    empty_rounds = 0
    for round_idx in range(30):
        if len(entities) >= target_total:
            break
        pending_cats = [c for c in CATEGORIES_12 if cat_counts[c] < per_cat_target]
        if not pending_cats:
            pending_cats = list(CATEGORIES_12)
        theme_hint = SUB_THEME_HINTS[round_idx % len(SUB_THEME_HINTS)]

        async def _gen_batch(cat: str) -> list[dict[str, Any]]:
            existing_cat = [e["name"] for e in entities if e.get("category") == cat]
            if len(existing_cat) > 100:
                rng_avoid = random.Random(round_idx * 997 + len(existing_cat))
                existing_sample = rng_avoid.sample(existing_cat, 100)
            else:
                existing_sample = existing_cat
            avoid_note = f"\n不要重复以下已有词：{'、'.join(existing_sample)}" if existing_sample else ""
            prompt = (
                f"请为 20 问猜物游戏生成 {batch_size} 个常见、清晰、无歧义的中文「{cat}」类具体目标词。{theme_hint}{avoid_note}\n"
                "严格输出 JSON 数组，每个元素包含 name（简短中文名称）、definition（一句话客观定义，不得包含名称本身）、"
                "aliases（常见别名字符串数组，可为空）。不要输出任何解释文字。"
            )
            raw = await client.chat(
                [{"role": "user", "content": prompt}],
                max_tokens=1600,
                temperature=0.7 + 0.05 * (round_idx % 3),
            )
            parsed = _extract_json_payload(raw)
            if not isinstance(parsed, list):
                return []
            out_batch: list[dict[str, Any]] = []
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                defn = str(item.get("definition") or "").strip()
                aliases = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()]
                if not name or not defn or len(name) > 16:
                    continue
                out_batch.append({
                    "name": name,
                    "category": cat,
                    "coarse_category": COARSEN_CATEGORY.get(cat, cat),
                    "definition": defn,
                    "aliases": aliases,
                })
            return out_batch

        results = await asyncio.gather(*[_gen_batch(c) for c in pending_cats], return_exceptions=True)
        added = 0
        for res in results:
            if not isinstance(res, list):
                continue
            for ent in res:
                nn = norm_text(ent["name"])
                if not nn or nn in seen_norm:
                    continue
                if _entity_overlaps_forbidden(ent["name"], ent["aliases"], forbidden):
                    continue
                seen_norm.add(nn)
                entities.append(ent)
                cat_counts[ent["category"]] += 1
                added += 1
                if len(entities) >= target_total:
                    break
            if len(entities) >= target_total:
                break
        _write_jsonl(out_path, entities)
        print(f"[Phase A] round={round_idx+1} added={added} total={len(entities)}/{target_total}", flush=True)
        if added == 0:
            empty_rounds += 1
            if empty_rounds >= 3:
                break
        else:
            empty_rounds = 0

    return entities


async def _judge_action(
    client: QEngineClient,
    entity: dict[str, Any],
    kind: str,
    text: str,
) -> str:
    target = entity["name"]
    defn = entity["definition"]
    aliases = "、".join(entity.get("aliases") or [])
    if kind == "ask":
        prompt = (
            f"你是20问猜物裁判。秘密目标：{target}"
            + (f"（别名：{aliases}）" if aliases else "")
            + f"。定义：{defn}。\n玩家提问：{text}\n"
            "仅输出一个英文单词：yes / no / inappropriate。"
        )
        valid = ("yes", "no", "inappropriate")
        default = "inappropriate"
    else:
        if norm_text(text) in {norm_text(x) for x in [target, *(entity.get("aliases") or [])]}:
            return "correct"
        prompt = (
            f"你是20问猜物裁判。秘密目标：{target}"
            + (f"（别名：{aliases}）" if aliases else "")
            + f"。定义：{defn}。\n玩家猜测：{text}\n"
            "仅输出一个英文单词：correct / wrong。"
        )
        valid = ("correct", "wrong")
        default = "wrong"
    raw = await client.chat([{"role": "user", "content": prompt}], max_tokens=8, temperature=0.0)
    tok = re.findall(r"[a-zA-Z]+", raw.lower())
    return tok[0] if (tok and tok[0] in valid) else default


async def _public_teacher_turn(
    client: QEngineClient,
    public_context: str,
    *,
    role_hint: str,
) -> dict[str, str]:
    """Public Teacher sees ONLY public_context (NEVER target/definition/aliases)."""
    prompt = (
        f"{public_context}\n\n"
        f"{role_hint}\n"
        "请严格输出一行 JSON："
        '{"ask": "一个能高效缩小范围的是/否问题？", "guess": "基于当前公开线索最可能的一个目标名称"}。'
        "不要输出其他内容。"
    )
    raw = await client.chat([{"role": "user", "content": prompt}], max_tokens=128, temperature=0.35)
    parsed = _extract_json_payload(raw)
    if isinstance(parsed, dict):
        return {
            "ask": _clean_single_question(str(parsed.get("ask") or "")),
            "guess": str(parsed.get("guess") or "").strip().strip("「」『』“”\"'。！!？?`"),
        }
    return {"ask": "", "guess": ""}


def _select_diverse_rows(
    rows: list[dict[str, Any]],
    max_count: int | None,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Select up to max_count rows balancing distinct sub-buckets and earlier/later turns."""
    if max_count is None or max_count <= 0 or len(rows) <= max_count:
        return rows
    if max_count == 1:
        return [rng.choice(rows) if rng else rows[len(rows) // 2]]
    # Prefer distinct sub-buckets first, then maximize turn spread (earliest + latest)
    by_turn = sorted(rows, key=lambda r: int((r.get("meta") or {}).get("turn") or 0))
    chosen: list[dict[str, Any]] = []
    used_idx: set[int] = set()
    seen_buckets: set[str] = set()
    # Pick earliest and latest from distinct buckets when possible
    candidates_order = list(range(len(by_turn)))
    if max_count == 2:
        half = len(by_turn) // 2
        early_pool = list(range(0, max(1, half)))
        late_pool = list(range(max(1, half), len(by_turn)))
        i_early = rng.choice(early_pool) if rng else early_pool[0]
        i_late = rng.choice(late_pool) if (rng and late_pool) else (late_pool[-1] if late_pool else len(by_turn) - 1)
        if i_early == i_late and len(by_turn) > 1:
            i_late = len(by_turn) - 1 if i_early == 0 else 0
        # If a rare sub-bucket exists (multi_no_pivot or guesser_battle), prefer swapping one slot to keep balance
        rare_idx = [
            i for i, r in enumerate(by_turn)
            if str((r.get("meta") or {}).get("sub_bucket") or "") in ("multi_no_pivot", "guesser_battle")
        ]
        if rare_idx and str((by_turn[i_late].get("meta") or {}).get("sub_bucket") or "") not in ("multi_no_pivot", "guesser_battle"):
            i_late = rng.choice(rare_idx) if rng else rare_idx[-1]
        return [by_turn[i_early], by_turn[i_late]]
    for idx in candidates_order:
        if len(chosen) >= max_count:
            break
        b = str((by_turn[idx].get("meta") or {}).get("sub_bucket") or "")
        if b not in seen_buckets:
            chosen.append(by_turn[idx])
            used_idx.add(idx)
            seen_buckets.add(b)
    if len(chosen) < max_count:
        remaining_idx = [i for i in candidates_order if i not in used_idx]
        if rng:
            rng.shuffle(remaining_idx)
        for idx in remaining_idx:
            if len(chosen) >= max_count:
                break
            chosen.append(by_turn[idx])
    return chosen


async def simulate_and_harvest_game(
    client: QEngineClient,
    policy: ObjectPolicy,
    entity: dict[str, Any],
    *,
    game_idx: int,
    opponent_mode: str,
    need_ask: bool,
    need_guess: bool,
    max_ask_per_game: int | None = None,
    max_guess_per_game: int | None = None,
    rng: random.Random | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one multi-yield 20Q game and harvest clean [ASK] and [GUESS] rows."""
    target_name = entity["name"]
    aliases = list(entity.get("aliases") or [])
    defn = entity["definition"]
    public_prompt = build_official_public_prompt(entity["category"], include_category_hint=True)

    # Zero-leakage sanity check on public_prompt (skip entities whose literal name appears in boilerplate, e.g. 裁判)
    if target_name in public_prompt or (defn and defn in public_prompt):
        return [], []

    turns: list[dict[str, Any]] = []
    asked_norm: set[str] = set()
    wrong_norm: set[str] = set()
    ask_rows: list[dict[str, Any]] = []
    guess_rows: list[dict[str, Any]] = []
    active_team = "A"

    for turn in range(1, 13):
        remaining = 21 - turn
        public_ctx = format_object_public_context(public_prompt, turns, active_team=active_team, remaining=remaining)
        is_opp = (active_team == "B")
        opp_wrong_guesses = sum(
            1 for t in turns if t["team"] == "B" and t["action"] == "answer" and t["verdict"] == "wrong"
        )
        yes_count = sum(1 for t in turns if t["action"] == "ask" and t["verdict"] == "yes")

        if is_opp and opponent_mode == "guesser" and turn >= 2 and turn % 2 == 0:
            role_hint = "你是偏激进猜题型对手。请提出一个探测问题并给出你最想尝试猜测的名称。"
        else:
            role_hint = "你是擅长信息增益二分的20问玩家。请提出最能区分剩余可能的是/否问题，并给出当前最可能的目标猜测。"

        suggestion = await _public_teacher_turn(client, public_ctx, role_hint=role_hint)
        cand_q = suggestion["ask"]
        cand_g = suggestion["guess"]

        # Harvest [ASK] supervised example (student perspective = exact ObjectPolicy._ask_prompt)
        # A guess still needs a real public history after the ASK quota fills.
        if (need_ask or need_guess) and _is_valid_single_question(cand_q, target_name, aliases, asked_norm):
            verdict_q = await _judge_action(client, entity, "ask", cand_q)
            if verdict_q in ("yes", "no"):
                ask_prompt = policy._ask_prompt(public_ctx)
                # Strict god-view check: target_name and definition NEVER inside [ASK] prompt
                if need_ask and target_name not in ask_prompt and (not defn or defn not in ask_prompt):
                    sub_bucket = _classify_ask_sub_bucket(turn, opponent_mode, turns)
                    ask_rows.append({
                        "id": f"v3_obj_ask_g{game_idx}_t{turn}",
                        "kind": "object",
                        "prefix": pp.PREFIXES["object_ask"],
                        "prompt": ask_prompt,
                        "target": cand_q,
                        "image": "",
                        "meta": {
                            "v3_bucket": "object_ask",
                            "sub_bucket": sub_bucket,
                            "target_name": target_name,
                            "aliases": aliases,
                            "category": entity["category"],
                            "opponent_mode": opponent_mode,
                            "turn": turn,
                            "judge_verdict": verdict_q,
                        },
                    })
                # Advance game state using the judged ask
                if not (is_opp and opponent_mode == "guesser" and turn >= 2 and turn % 2 == 0):
                    turns.append({
                        "turn": turn,
                        "team": active_team,
                        "action": "ask",
                        "text": cand_q,
                        "verdict": verdict_q,
                    })
                    asked_norm.add(norm_text(cand_q))
            else:
                verdict_q = "inappropriate"
        else:
            verdict_q = "skipped"

        # Harvest [GUESS] supervised example when narrowing clues exist
        if (
            need_guess
            and (turn >= 4 or yes_count >= 2 or opp_wrong_guesses >= 2)
            and norm_text(target_name) not in wrong_norm
        ):
            guess_prompt = policy._guess_prompt(public_ctx)
            if target_name not in guess_prompt and (not defn or defn not in guess_prompt):
                guess_rows.append({
                    "id": f"v3_obj_guess_g{game_idx}_t{turn}",
                    "kind": "object",
                    "prefix": pp.PREFIXES["object_guess"],
                    "prompt": guess_prompt,
                    "target": target_name,
                    "image": "",
                    "meta": {
                        "v3_bucket": "object_guess",
                        "sub_bucket": "guesser_battle" if opponent_mode == "guesser" else "standard_narrowed",
                        "target_name": target_name,
                        "aliases": aliases,
                        "category": entity["category"],
                        "opponent_mode": opponent_mode,
                        "turn": turn,
                        "yes_count": yes_count,
                        "opp_wrong_guesses": opp_wrong_guesses,
                    },
                })

        # Ensure turn advances if opponent guesser turn or if ask was skipped
        if is_opp and opponent_mode == "guesser" and turn >= 2 and turn % 2 == 0:
            g_text = cand_g if (cand_g and norm_text(cand_g) not in wrong_norm) else "未知物品"
            g_verdict = await _judge_action(client, entity, "answer", g_text)
            turns.append({
                "turn": turn,
                "team": active_team,
                "action": "answer",
                "text": g_text,
                "verdict": g_verdict,
            })
            if g_verdict == "wrong":
                wrong_norm.add(norm_text(g_text))
            elif g_verdict == "correct":
                break
        elif verdict_q in ("skipped", "inappropriate"):
            # Stop stalled trajectory cleanly
            break

        active_team = "B" if active_team == "A" else "A"

    return (
        _select_diverse_rows(ask_rows, max_ask_per_game, rng),
        _select_diverse_rows(guess_rows, max_guess_per_game, rng),
    )


async def run_factory(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    forbidden, forb_stats = build_forbidden_set(args.object_train, args.unseen_48)

    if args.dry_run:
        audit = {
            "task": "W9-H1b_object_factory_dry_run",
            "dry_run": True,
            "qengine_endpoint": args.qengine_endpoint,
            "max_concurrency": 2,
            "target_ask": args.target_ask,
            "target_guess": args.target_guess,
            "forbidden_stats": forb_stats,
            "categories": list(CATEGORIES_12),
            "out_dir": str(args.out_dir),
        }
        audit_path = args.out_dir / "w9h1b_object_factory_audit.json"
        audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return audit

    client = QEngineClient(args.qengine_endpoint, model=args.model, max_concurrency=2)
    try:
        client.resolve_model()
    except Exception:
        pass

    entities_path = args.out_dir / "v3_object_entities.jsonl"
    ask_path = args.out_dir / "object_ask.jsonl"
    guess_path = args.out_dir / "object_guess.jsonl"
    progress_path = args.out_dir / "progress.json"

    entities = await generate_entity_pool(
        client,
        out_path=entities_path,
        forbidden=forbidden,
        min_entities=args.min_entities,
        max_entities=args.max_entities,
    )
    if not entities:
        raise ValueError("Phase A generated 0 valid entities")

    ask_rows = _load_jsonl_if_exists(ask_path)
    guess_rows = _load_jsonl_if_exists(guess_path)
    completed_games = 0
    if progress_path.is_file():
        prog = json.loads(progress_path.read_text(encoding="utf-8"))
        completed_games = int(prog.get("completed_games", 0))

    policy = ObjectPolicy(mode="entropy_first")
    rng = random.Random(args.seed)
    order = list(entities)
    rng.shuffle(order)

    seen_ask_pairs: set[tuple[str, str]] = {
        (str(r.get("prompt") or ""), str(r.get("target") or "")) for r in ask_rows
    }
    max_games = args.max_games if args.max_games is not None else max(len(order), 1500)
    games_run = 0
    for game_idx in range(completed_games, max_games):
        if len(ask_rows) >= args.target_ask and len(guess_rows) >= args.target_guess:
            break
        ent = order[game_idx % len(order)]
        opponent_mode = "guesser" if (game_idx % 2 == 0) else "asker"
        new_asks, new_guesses = await simulate_and_harvest_game(
            client,
            policy,
            ent,
            game_idx=game_idx,
            opponent_mode=opponent_mode,
            need_ask=len(ask_rows) < args.target_ask,
            need_guess=len(guess_rows) < args.target_guess,
            max_ask_per_game=args.max_ask_per_game,
            max_guess_per_game=args.max_guess_per_game,
            rng=rng,
        )
        dedup_new_asks: list[dict[str, Any]] = []
        for row in new_asks:
            key = (str(row.get("prompt") or ""), str(row.get("target") or ""))
            if key not in seen_ask_pairs:
                seen_ask_pairs.add(key)
                dedup_new_asks.append(row)
        ask_rows.extend(dedup_new_asks[: max(0, args.target_ask - len(ask_rows))])
        guess_rows.extend(new_guesses[: max(0, args.target_guess - len(guess_rows))])
        games_run += 1
        completed_games = game_idx + 1

        if games_run % 10 == 0 or (len(ask_rows) >= args.target_ask and len(guess_rows) >= args.target_guess):
            _write_jsonl(ask_path, ask_rows)
            _write_jsonl(guess_path, guess_rows)
            progress_path.write_text(
                json.dumps(
                    {
                        "completed_games": completed_games,
                        "ask_count": len(ask_rows),
                        "guess_count": len(guess_rows),
                        "max_qengine_concurrency": client.max_active,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                f"[Phase B] games={completed_games} ask={len(ask_rows)}/{args.target_ask} "
                f"guess={len(guess_rows)}/{args.target_guess}",
                flush=True,
            )

    _write_jsonl(ask_path, ask_rows)
    _write_jsonl(guess_path, guess_rows)
    ask_sub = Counter(str((r.get("meta") or {}).get("sub_bucket") or "unknown") for r in ask_rows)
    guess_sub = Counter(str((r.get("meta") or {}).get("sub_bucket") or "unknown") for r in guess_rows)
    ask_targets = {str((r.get("meta") or {}).get("target_name") or "") for r in ask_rows if (r.get("meta") or {}).get("target_name")}
    guess_targets = {str((r.get("meta") or {}).get("target_name") or "") for r in guess_rows if (r.get("meta") or {}).get("target_name")}
    audit = {
        "task": "W9-H1b_object_factory",
        "dry_run": False,
        "qengine_endpoint": args.qengine_endpoint,
        "model": client.model,
        "max_qengine_concurrency": client.max_active,
        "qengine_requests": client.requests,
        "qengine_errors": client.errors,
        "forbidden_stats": forb_stats,
        "entities_count": len(entities),
        "completed_games": completed_games,
        "ask_count": len(ask_rows),
        "guess_count": len(guess_rows),
        "distinct_ask_targets": len(ask_targets),
        "distinct_guess_targets": len(guess_targets),
        "distinct_all_targets": len(ask_targets | guess_targets),
        "max_ask_per_game": args.max_ask_per_game,
        "max_guess_per_game": args.max_guess_per_game,
        "ask_sub_buckets": dict(ask_sub),
        "guess_sub_buckets": dict(guess_sub),
        "elapsed_s": round(time.perf_counter() - started, 2),
        "outputs": {
            "entities": str(entities_path),
            "object_ask": str(ask_path),
            "object_guess": str(guess_path),
        },
    }
    (args.out_dir / "w9h1b_object_factory_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="W9-H1b resumable 3090 20Q V3 data factory.")
    parser.add_argument("--qengine-endpoint", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--object-train", type=Path, default=Path("experiments/object20/object_facts_train.json"))
    parser.add_argument("--unseen-48", type=Path, default=Path("experiments/object20/unseen_targets_48.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/v3_raw/object"))
    parser.add_argument("--min-entities", type=int, default=1100)
    parser.add_argument("--max-entities", type=int, default=None)
    parser.add_argument("--target-ask", type=int, default=1600)
    parser.add_argument("--target-guess", type=int, default=1400)
    parser.add_argument("--max-ask-per-game", type=int, default=None)
    parser.add_argument("--max-guess-per-game", type=int, default=None)
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--dry-run", action="store_true", default=False)
    args = parser.parse_args()

    audit = asyncio.run(run_factory(args))
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
