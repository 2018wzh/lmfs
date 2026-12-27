"""W7-F: 3 Consecutive Live 16-Card Official pk.py <-> pk_server.py <-> vLLM Rehearsal Runner.

Strict compliance:
- Draws banks EXCLUSIVELY from contracts/split_manifest.json ["splits"]["dev"].
- Refuses any bank in calib or locked_holdout (calib=0, locked_holdout=0).
- Strictly launches vLLM on physical GPU 4 via serving.launch_vllm.Server.
- Guarantees full cleanup of pk_server subprocesses and vLLM process group.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.sandbox import SandboxPool
from practice import pk
from serving.launch_vllm import Server as VLLMServer, gpu_mib


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").strip().lower()).strip("。.,，！!？?\"'“”‘’")


def _extract_numeric(text: str) -> float | None:
    s = (text or "").strip().replace("−", "-").replace(",", "")
    m = re.search(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _grade_submission(kind: str, text: str, reference: str, hint_active: bool, sandbox: SandboxPool) -> tuple[bool, str]:
    ans = (text or "").strip()
    ref = (reference or "").strip()
    if not ans:
        return False, "empty"

    if kind == "arc":
        try:
            a_grid = json.loads(ans)
            r_grid = json.loads(ref)
            ok = a_grid == r_grid
            return ok, "arc_exact" if ok else "arc_mismatch"
        except (ValueError, TypeError):
            return False, "arc_invalid_json"

    if kind == "code":
        tests = [ln.strip() for ln in ref.splitlines() if ln.strip().startswith("assert ")]
        if not tests:
            return bool(ans.startswith("def ")), "code_no_asserts"
        res = sandbox.verify_code(ans, tests, 5.0)
        passed = int(res.get("passed", 0))
        total = int(res.get("total", len(tests)))
        ok = res.get("status") == "done" and total > 0 and passed == total
        return ok, f"code_{passed}/{total}_{res.get('status')}"

    if kind == "math":
        if hint_active:
            m_ref = re.search(r"求助单选[：:]\s*([A-D])", ref)
            if m_ref:
                ok = ans.upper().startswith(m_ref.group(1))
                return ok, f"math_choice_ref_{m_ref.group(1)}"
            m_ans = re.match(r"^\s*([A-D])\b", ans.upper())
            return bool(m_ans), "math_choice_format"
        m_direct = re.search(r"直接作答[：:]\s*([^\n]+)", ref)
        ref_str = m_direct.group(1).strip() if m_direct else ref
        a_num = _extract_numeric(ans)
        r_num = _extract_numeric(ref_str)
        if a_num is not None and r_num is not None:
            ok = abs(a_num - r_num) <= 1e-6 * max(1.0, abs(a_num), abs(r_num))
            return ok, "math_num_match" if ok else "math_num_mismatch"
        ok = _norm(ans) == _norm(ref_str)
        return ok, "math_str_match" if ok else "math_str_mismatch"

    if kind == "poem":
        na, nr = _norm(ans), _norm(ref)
        ok = bool(na) and (na == nr or na in nr or nr in na)
        return ok, "poem_match" if ok else "poem_mismatch"

    if kind == "picture":
        na, nr = _norm(ans), _norm(ref)
        ok = bool(na) and (na == nr or na in nr or nr in na)
        return ok, "picture_match" if ok else "picture_mismatch"

    if kind == "riddle":
        na, nr = _norm(ans), _norm(ref)
        ok = bool(na) and (na == nr or na in nr or nr in na)
        return ok, "riddle_match" if ok else "riddle_mismatch"

    if kind == "cast":
        na, nr = _norm(ans), _norm(ref)
        ok = bool(na) and (na == nr or nr in na)
        return ok, "cast_match" if ok else "cast_mismatch"

    if kind == "object":
        na, nr = _norm(ans), _norm(ref)
        ok = bool(na) and (na == nr or nr in na)
        return ok, "object_exact" if ok else "object_mismatch"

    return _norm(ans) == _norm(ref), "fallback"


def _mock_object_reply(question: str, reference: str) -> str:
    """Lightweight deterministic mock referee for 20-questions rehearsal."""
    q = _norm(question)
    r = _norm(reference)
    if r and r in q:
        return "是"
    return "否"


async def _wait_for(predicate, *, timeout: float = 10.0, interval: float = 0.03, desc: str = "condition") -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    raise TimeoutError(f"Timed out waiting for {desc}")


async def _health_check(port: int) -> tuple[int, str, str | None]:
    async with httpx.AsyncClient(trust_env=False, timeout=2.0) as client:
        r = await client.get(f"http://127.0.0.1:{port}/health")
        return r.status_code, r.text, r.headers.get("x-lmfs-agent")


def _load_dev_banks(manifest_path: Path, banks_root: Path, requested: list[str] | None, count: int) -> list[str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = manifest["splits"]
    dev_set = set(splits["dev"])
    calib_set = set(splits["calib"])
    holdout_set = set(splits["locked_holdout"])
    selected = requested if requested else list(splits["dev"][:count])
    for bid in selected:
        if bid in calib_set or bid in holdout_set or bid not in dev_set:
            raise ValueError(f"COMPLIANCE VIOLATION: bank {bid!r} is NOT in splits.dev!")
        cards_file = banks_root / bid / "cards.json"
        if not cards_file.exists():
            raise FileNotFoundError(f"Missing bank file: {cards_file}")
    return selected


def _spawn_pk_server(
    port: int,
    backend_url: str,
    model_path: str,
    help_if_free: bool,
    log_path: Path,
    cast_temperature: float = 1.0,
    arc_search_budget_s: float = 4.0,
    submit_margin_ms: float = 300.0,
    cast_ensemble: bool = False,
    code_codet: bool = False,
    object_policy: str = "entropy_first",
    math_multi_calc: bool = False,
    arc_cpu_solver: bool = True,
    smart_help: bool = True,
) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "harness.pk_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--backend-url",
        backend_url,
        "--model",
        model_path,
        "--submit-margin-ms",
        str(submit_margin_ms),
        "--cast-temperature",
        str(cast_temperature),
        "--arc-search-budget-s",
        str(arc_search_budget_s),
        "--object-policy",
        str(object_policy),
        "--arc-cpu-solver" if arc_cpu_solver else "--no-arc-cpu-solver",
        "--smart-help" if smart_help else "--no-smart-help",
    ]
    if help_if_free:
        cmd.append("--help-if-free")
    if cast_ensemble:
        cmd.append("--cast-ensemble")
    if code_codet:
        cmd.append("--code-codet")
    if math_multi_calc:
        cmd.append("--math-multi-calc")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


async def run_single_match(
    match_idx: int,
    bank_id: str,
    cards_path: Path,
    port_a: int,
    port_b: int,
    sandbox: SandboxPool,
    replay_fp,
) -> dict[str, Any]:
    raw_cards = json.loads(cards_path.read_text(encoding="utf-8"))
    cards = [pk.Card(**c) for c in raw_cards]
    pk.prepare(cards)

    setup = pk.Setup(
        cards=cards,
        preview_seconds=5,
        answer_seconds=10,
        code_seconds=30,
        help_seconds=10,
        receipt_skew_ms=1000,
        buzz_seconds=20,
    )

    # Pre-match health check must be 200 ready
    h_pre_a = await _health_check(port_a)
    h_pre_b = await _health_check(port_b)
    assert h_pre_a == (200, "ready", "1"), f"Team A pre-match health failed: {h_pre_a}"
    assert h_pre_b == (200, "ready", "1"), f"Team B pre-match health failed: {h_pre_b}"

    g = pk.Game(setup)
    g.bank = bank_id
    g.ports = {"A": f"127.0.0.1:{port_a}", "B": f"127.0.0.1:{port_b}"}
    sup_task = asyncio.create_task(pk.supervise(g))

    t_match0 = time.perf_counter()
    card_records: list[dict[str, Any]] = []
    illegal_actions = 0
    timeouts = 0
    crashes = 0
    visual_refresh_events = 0
    opponent_buzz_cancels = 0
    latencies_ms: list[float] = []
    by_kind: dict[str, dict[str, Any]] = defaultdict(lambda: {"cards": 0, "correct": 0, "wrong": 0, "unresolved": 0, "latencies_ms": []})

    try:
        await _wait_for(lambda: len(g.online) == 2, timeout=10.0, desc="both teams online")
        # Busy check during match
        h_busy_a = await _health_check(port_a)
        h_busy_b = await _health_check(port_b)
        assert h_busy_a == (409, "busy", "1"), f"Team A busy health failed: {h_busy_a}"
        assert h_busy_b == (409, "busy", "1"), f"Team B busy health failed: {h_busy_b}"

        g.judge("start")

        for card_num in range(1, 17):
            await _wait_for(
                lambda: (g.tick() or True) and g.number == card_num and g.phase in ("preview", "buzz", "answer", "judge", "between", "finished"),
                timeout=15.0,
                desc=f"match {match_idx} card {card_num} open",
            )
            card = g.card
            kind = card.kind
            t_card0 = time.perf_counter()
            card_turns = 0
            card_help_teams: list[str] = []
            card_picked_teams: list[str] = []
            card_outcome = "unknown"
            card_winner: str | None = None
            card_buzz_team: str | None = None
            card_wrong_count = 0
            seen_events = 0

            # Track exact card resolution loop (supports full 20-turn object, cast pick, help, opponent turnover).
            while g.number == card_num and g.phase not in ("between", "finished"):
                g.tick()
                if g.phase == "sync_error":
                    crashes += 1
                    ev_tail = g.events[-1] if g.events else {}
                    replay_fp.write(json.dumps({
                        "match": match_idx, "bank": bank_id, "card": card_num, "kind": kind,
                        "event": "sync_error", "detail": ev_tail,
                    }, ensure_ascii=False) + "\n")
                    break

                # Process newly added events for telemetry
                while seen_events < len(g.events):
                    ev = g.events[seen_events]
                    seen_events += 1
                    act = ev.get("action") or ev.get("type") or ""
                    if act == "help" and ev.get("team"):
                        card_help_teams.append(ev["team"])
                    elif act == "pick" and ev.get("team"):
                        card_picked_teams.append(ev["team"])
                        visual_refresh_events += 1
                    elif act == "buzz" and ev.get("team"):
                        if card_buzz_team is None:
                            card_buzz_team = ev["team"]
                        else:
                            opponent_buzz_cancels += 1
                    elif act in ("timeout", "answer_timeout"):
                        timeouts += 1
                    elif act == "illegal":
                        illegal_actions += 1
                    if "timeout" in str(ev.get("reason", "")).lower():
                        timeouts += 1

                if g.phase == "judge" and g.pending is not None:
                    card_turns += 1
                    pending = dict(g.pending)
                    team = g.active
                    p_type = pending.get("type", "")
                    p_text = pending.get("text", "")
                    t_lat_ms = round((time.perf_counter() - t_card0) * 1000.0, 1)
                    latencies_ms.append(t_lat_ms)
                    by_kind[kind]["latencies_ms"].append(t_lat_ms)

                    hint_active = bool(g.hints.get(team))
                    if kind == "object" and p_type == "ask":
                        reply = _mock_object_reply(p_text, card.reference)
                        g.judge("yes" if reply == "是" else "no")
                        replay_fp.write(json.dumps({
                            "match": match_idx, "bank": bank_id, "card": card_num, "kind": kind,
                            "turn": card_turns, "team": team, "action": "ask", "text": p_text, "reply": reply,
                            "latency_ms": t_lat_ms,
                        }, ensure_ascii=False) + "\n")
                    else:
                        ok, grade_tag = _grade_submission(kind, p_text, card.reference, hint_active, sandbox)
                        replay_fp.write(json.dumps({
                            "match": match_idx, "bank": bank_id, "card": card_num, "kind": kind,
                            "turn": card_turns, "team": team, "action": p_type or "answer",
                            "text": p_text[:200], "hint_active": hint_active, "ok": ok, "grade": grade_tag,
                            "latency_ms": t_lat_ms, "used": dict(g.used), "score": dict(g.score),
                        }, ensure_ascii=False) + "\n")
                        if ok:
                            card_outcome = "correct"
                            card_winner = team
                            g.judge("correct")
                        else:
                            card_wrong_count += 1
                            opponent_buzz_cancels += 1
                            g.judge("wrong")
                            # After wrong, pk.py may switch to opponent or resolve card.
                    continue

                if g.phase in ("preview", "buzz", "answer"):
                    # Wait briefly for next state mutation
                    try:
                        await asyncio.wait_for(g.changed.wait(), timeout=0.15)
                        g.changed.clear()
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(0.05)

            # Finalize card outcome
            if card_outcome == "unknown":
                if g.phase == "between" or g.phase == "finished":
                    card_outcome = "unresolved"
                else:
                    card_outcome = g.phase

            card_lat_ms = round((time.perf_counter() - t_card0) * 1000.0, 1)
            by_kind[kind]["cards"] += 1
            if card_outcome == "correct":
                by_kind[kind]["correct"] += 1
            elif card_wrong_count > 0:
                by_kind[kind]["wrong"] += 1
            else:
                by_kind[kind]["unresolved"] += 1

            rec = {
                "card": card_num,
                "kind": kind,
                "outcome": card_outcome,
                "winner": card_winner,
                "buzz_team": card_buzz_team,
                "turns": card_turns,
                "helps": card_help_teams,
                "picks": card_picked_teams,
                "wrong_submissions": card_wrong_count,
                "elapsed_ms": card_lat_ms,
                "score_after": dict(g.score),
                "used_after": dict(g.used),
            }
            card_records.append(rec)

            if card_num < 16 and g.phase == "between":
                g.judge("next")

        await _wait_for(lambda: (g.tick() or True) and g.phase == "finished", timeout=5.0, desc="match finished")
    finally:
        sup_task.cancel()
        await asyncio.gather(sup_task, return_exceptions=True)

    # Post-match health check must return 200 ready
    await asyncio.sleep(0.3)
    h_post_a = await _health_check(port_a)
    h_post_b = await _health_check(port_b)
    post_ready_ok = (h_post_a == (200, "ready", "1") and h_post_b == (200, "ready", "1"))

    used_a, used_b = int(g.used["A"]), int(g.used["B"])
    paid_helps = max(0, used_a - 2) + max(0, used_b - 2)
    lats_sorted = sorted(latencies_ms)
    p50 = lats_sorted[len(lats_sorted) // 2] if lats_sorted else 0.0
    p95 = lats_sorted[min(len(lats_sorted) - 1, int(len(lats_sorted) * 0.95))] if lats_sorted else 0.0

    by_kind_summary = {}
    for k, v in sorted(by_kind.items()):
        kl = sorted(v["latencies_ms"])
        by_kind_summary[k] = {
            "cards": v["cards"],
            "correct": v["correct"],
            "wrong": v["wrong"],
            "unresolved": v["unresolved"],
            "p50_ms": kl[len(kl) // 2] if kl else 0.0,
            "max_ms": kl[-1] if kl else 0.0,
        }

    return {
        "match": match_idx,
        "bank": bank_id,
        "split": "dev",
        "cards_completed": len(card_records),
        "elapsed_s": round(time.perf_counter() - t_match0, 2),
        "final_score": dict(g.score),
        "used_help": dict(g.used),
        "paid_helps": paid_helps,
        "illegal_actions": illegal_actions,
        "timeouts": timeouts,
        "crashes": crashes,
        "visual_refresh_events": visual_refresh_events,
        "opponent_buzz_cancels": opponent_buzz_cancels,
        "health_checks": {
            "pre_A": list(h_pre_a),
            "pre_B": list(h_pre_b),
            "busy_A": list(h_busy_a),
            "busy_B": list(h_busy_b),
            "post_A": list(h_post_a),
            "post_B": list(h_post_b),
            "all_ok": post_ready_ok,
        },
        "latency_ms": {
            "count": len(latencies_ms),
            "p50": round(p50, 1),
            "p95": round(p95, 1),
            "max": round(lats_sorted[-1], 1) if lats_sorted else 0.0,
        },
        "by_kind": by_kind_summary,
        "cards": card_records,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--banks", nargs="*", default=None)
    parser.add_argument("--num-matches", type=int, default=3)
    parser.add_argument("--vllm-port", type=int, default=18084)
    parser.add_argument("--port-a", type=int, default=18101)
    parser.add_argument("--port-b", type=int, default=18102)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--cast-temperature", type=float, default=1.0)
    parser.add_argument("--arc-search-budget-s", type=float, default=4.0)
    parser.add_argument("--submit-margin-ms", type=float, default=300.0)
    parser.add_argument("--cast-ensemble", action="store_true", default=False)
    parser.add_argument("--code-codet", action="store_true", default=False)
    parser.add_argument("--object-policy", default="entropy_first")
    parser.add_argument("--math-multi-calc", action="store_true", default=False)
    parser.add_argument("--arc-cpu-solver", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smart-help", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--help-if-free", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest_path = ROOT / "contracts" / "split_manifest.json"
    banks_root = ROOT / "benchmark" / "banks"
    selected_banks = _load_dev_banks(manifest_path, banks_root, args.banks, args.num_matches)
    print(f"[rehearse] Selected DEV banks ONLY: {selected_banks} (calib=0, locked_holdout=0)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vllm_log = args.out_dir / "vllm_rehearsal.log"
    srv_a_log = args.out_dir / "pk_server_a.log"
    srv_b_log = args.out_dir / "pk_server_b.log"
    replay_path = args.out_dir / "protocol_replay.jsonl"
    report_path = args.out_dir / "rehearsal_report.json"

    backend_url = f"http://127.0.0.1:{args.vllm_port}/v1/"
    proc_a: subprocess.Popen | None = None
    proc_b: subprocess.Popen | None = None
    matches: list[dict[str, Any]] = []

    async with VLLMServer(args.vllm_port, vllm_log, model=args.model, max_model_len=args.max_model_len) as vllm:
        print(f"[rehearse] vLLM ready on port {args.vllm_port} in {vllm.startup_s:.1f}s", flush=True)
        try:
            proc_a = _spawn_pk_server(
                args.port_a,
                backend_url,
                args.model,
                help_if_free=args.help_if_free,
                log_path=srv_a_log,
                cast_temperature=args.cast_temperature,
                arc_search_budget_s=args.arc_search_budget_s,
                submit_margin_ms=args.submit_margin_ms,
                cast_ensemble=args.cast_ensemble,
                code_codet=args.code_codet,
                object_policy=args.object_policy,
                math_multi_calc=args.math_multi_calc,
                arc_cpu_solver=args.arc_cpu_solver,
                smart_help=args.smart_help,
            )
            proc_b = _spawn_pk_server(
                args.port_b,
                backend_url,
                args.model,
                help_if_free=args.help_if_free,
                log_path=srv_b_log,
                cast_temperature=args.cast_temperature,
                arc_search_budget_s=args.arc_search_budget_s,
                submit_margin_ms=args.submit_margin_ms,
                cast_ensemble=args.cast_ensemble,
                code_codet=args.code_codet,
                object_policy=args.object_policy,
                math_multi_calc=args.math_multi_calc,
                arc_cpu_solver=args.arc_cpu_solver,
                smart_help=args.smart_help,
            )
            print(
                f"[rehearse] Spawning pk_server A/B with cast_temperature={args.cast_temperature} "
                f"arc_search_budget_s={args.arc_search_budget_s} submit_margin_ms={args.submit_margin_ms} "
                f"cast_ensemble={args.cast_ensemble} code_codet={args.code_codet} "
                f"object_policy={args.object_policy} math_multi_calc={args.math_multi_calc} "
                f"arc_cpu_solver={args.arc_cpu_solver} smart_help={args.smart_help} "
                f"help_if_free={args.help_if_free}",
                flush=True,
            )

            for name, port, proc in (("A", args.port_a, proc_a), ("B", args.port_b, proc_b)):
                for _ in range(60):
                    if proc.poll() is not None:
                        raise RuntimeError(f"pk_server {name} exited early with code {proc.returncode}")
                    try:
                        code, body, hdr = await _health_check(port)
                        if (code, body, hdr) == (200, "ready", "1"):
                            break
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(0.5)
                else:
                    raise TimeoutError(f"pk_server {name} did not become ready on port {port}")
            print(f"[rehearse] Both pk_server instances ready on {args.port_a}, {args.port_b}", flush=True)

            with SandboxPool(max_workers=2) as sandbox, replay_path.open("w", encoding="utf-8") as replay_fp:
                for i, bid in enumerate(selected_banks, 1):
                    print(f"[rehearse] Starting Match {i}/{len(selected_banks)} bank={bid} ...", flush=True)
                    m = await run_single_match(
                        i,
                        bid,
                        banks_root / bid / "cards.json",
                        args.port_a,
                        args.port_b,
                        sandbox,
                        replay_fp,
                    )
                    replay_fp.flush()
                    matches.append(m)
                    print(
                        f"[rehearse] Match {i} DONE: cards={m['cards_completed']}/16 score={m['final_score']} "
                        f"used={m['used_help']} paid={m['paid_helps']} illegal={m['illegal_actions']} "
                        f"timeouts={m['timeouts']} crashes={m['crashes']} p50={m['latency_ms']['p50']}ms "
                        f"p95={m['latency_ms']['p95']}ms elapsed={m['elapsed_s']}s",
                        flush=True,
                    )
        finally:
            _stop_proc(proc_a)
            _stop_proc(proc_b)

    total_cards = sum(m["cards_completed"] for m in matches)
    total_paid = sum(m["paid_helps"] for m in matches)
    total_illegal = sum(m["illegal_actions"] for m in matches)
    total_timeouts = sum(m["timeouts"] for m in matches)
    total_crashes = sum(m["crashes"] for m in matches)
    total_vis = sum(m["visual_refresh_events"] for m in matches)
    total_cancels = sum(m["opponent_buzz_cancels"] for m in matches)
    all_health_ok = all(m["health_checks"]["all_ok"] for m in matches)

    forwarded_flags = {
        "cast_temperature": args.cast_temperature,
        "arc_search_budget_s": args.arc_search_budget_s,
        "submit_margin_ms": args.submit_margin_ms,
        "cast_ensemble": args.cast_ensemble,
        "code_codet": args.code_codet,
        "object_policy": args.object_policy,
        "math_multi_calc": args.math_multi_calc,
        "arc_cpu_solver": args.arc_cpu_solver,
        "smart_help": args.smart_help,
        "help_if_free": args.help_if_free,
    }
    report = {
        "tag": "w7f_live_3match_rehearsal",
        "split_policy": {"dev_only": True, "calib_count": 0, "locked_holdout_count": 0},
        "model": args.model,
        **forwarded_flags,
        "forwarded_flags": forwarded_flags,
        "banks": selected_banks,
        "matches_completed": len(matches),
        "total_cards_completed": total_cards,
        "total_paid_helps": total_paid,
        "total_illegal_actions": total_illegal,
        "total_timeouts": total_timeouts,
        "total_crashes": total_crashes,
        "total_visual_refresh_events": total_vis,
        "total_opponent_buzz_cancels": total_cancels,
        "all_health_transitions_ok": all_health_ok,
        "vllm_startup_s": round(vllm.startup_s or 0.0, 2),
        "gpu4_mib_after_cleanup": gpu_mib(),
        "matches": matches,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[rehearse] Wrote report: {report_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
