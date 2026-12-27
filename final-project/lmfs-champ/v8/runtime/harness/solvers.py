"""Unified Anytime Solvers for all 8 LMFS 2026 tasks (strict Zero-RAG at runtime)."""
from __future__ import annotations

import asyncio
import os
import json
import math
import re
from harness.v8 import on
from harness import v9
from harness import v9_consistency as consistency
from harness import hybrid_decision as hybrid
from harness import checks_v8 as checks
import time
from typing import Any, Awaitable, Callable

from contracts import prompt_protocol as pp
from harness.cast_ensemble import choose_tile_with_pick, score_cast_ensemble
from harness.code_codet import run_codet
from harness.math_fusion import fuse_math_help_evidence, run_math_multi_calc
from harness.math_guard import resolve_math_conflict, strict_numeric as _strict_numeric
from harness.object_policy import ObjectPolicy, format_object_public_context, pair_pk_object_events
from harness.sandbox import check_ast_compliance
from harness.session import Candidate, QuestionSession
from serving.backend import GenerationRequest
from harness import flexible, exact_check, native_gate
from harness.visual_recheck import note, review_view


def _clean_output(text: str) -> str:
    s = text.strip()
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1].strip()
    if "<think>" in s:
        return ""
    return re.sub(r"^答案[：:]\s*", "", s).strip()


_POEM_RERANK_TEMPS: tuple[float, ...] = (0.25, 0.45, 0.65)
_POEM_RERANK_HINTS: tuple[str, ...] = (
    "\n严格只输出{n}个缺失汉字，按原顺序。",
    "\n请仅填写缺失的{n}个汉字，不要标点或解释。",
    "\n直接依次写出空缺处的{n}个汉字。",
)


def _make_generation_request(
    prompt: str,
    *,
    max_tokens: int,
    image: Any = None,
    regex: str | None = None,
    temperature: float | None = None,
) -> GenerationRequest:
    kwargs: dict[str, Any] = {"max_tokens": max_tokens}
    if image is not None:
        kwargs["image"] = image
    if regex is not None:
        kwargs["regex"] = regex
    if temperature is not None and "temperature" in GenerationRequest.__dataclass_fields__:
        kwargs["temperature"] = temperature
    return GenerationRequest(prompt, **kwargs)


def _parse_arc_examples(prompt: str) -> tuple[list[tuple[list[list[int]], list[list[int]]]], list[list[int]]]:
    decoder = json.JSONDecoder()
    pairs: list[tuple[list[list[int]], list[list[int]]]] = []
    for match in re.finditer(r"--Example \d+--\s*INPUT:\s*", prompt):
        inp, used = decoder.raw_decode(prompt[match.end():])
        tail = prompt[match.end() + used:]
        output = re.match(r"\s*OUTPUT:\s*", tail)
        if not output:
            raise ValueError("Missing public ARC output")
        out, _ = decoder.raw_decode(tail[output.end():])
        pairs.append((inp, out))
    test = re.search(r"--Test Input--\s*", prompt)
    if not pairs or not test:
        raise ValueError("Missing public ARC examples")
    test_inp, _ = decoder.raw_decode(prompt[test.end():])
    for grid in [test_inp, *[g for pair in pairs for g in pair]]:
        pp.grid_to_compact(grid)
    return pairs, test_inp


def _predicted_grid_shape(
    pairs: list[tuple[list[list[int]], list[list[int]]]],
    test_inp: list[list[int]],
) -> tuple[int, int] | None:
    shape = lambda g: (len(g), len(g[0]))
    outputs = {shape(y) for _, y in pairs}
    if all(shape(x) == shape(y) for x, y in pairs):
        return shape(test_inp)
    if len(outputs) == 1:
        return next(iter(outputs))
    return None


def _grid_regex(
    pairs: list[tuple[list[list[int]], list[list[int]]]],
    test_inp: list[list[int]],
) -> str:
    shape = _predicted_grid_shape(pairs, test_inp)
    if shape is None:
        return r"[0-9]{1,30}(?:\n[0-9]{1,30}){0,29}"
    h, w = shape
    return rf"[0-9]{{{w}}}(?:\n[0-9]{{{w}}}){{{h - 1}}}"


def _grid_budget(
    pairs: list[tuple[list[list[int]], list[list[int]]]],
    test_inp: list[list[int]],
) -> int:
    shape = _predicted_grid_shape(pairs, test_inp)
    if shape is None:
        return 1024
    h, w = shape
    return min(1024, h * w + h + 16)


def _extract_public_code_tests(state):
    tests = _original_tests(state)
    if not tests and v9.enabled("CODE_DOCTEST"):
        return v9.examples(state.get("prompt", ""))
    return tests


def _original_tests(state: dict[str, Any]) -> list[str]:
    tests = state.get("tests") or state.get("public_tests")
    if isinstance(tests, list):
        return [t for t in tests if isinstance(t, str) and t.strip()]
    if isinstance(tests, str):
        return [ln.strip() for ln in tests.splitlines() if ln.strip().startswith("assert ")]
    prompt = state.get("prompt", "")
    return [ln.strip() for ln in prompt.splitlines() if ln.strip().startswith("assert ")]


def _format_object_public_history(state: dict[str, Any]) -> str:
    turns = pair_pk_object_events(state)
    active = state.get("active") if "active" in state else state.get("team")
    remaining = state.get("remaining")
    return format_object_public_context(
        str(state.get("prompt") or ""),
        turns,
        active_team=active,
        remaining=int(remaining) if remaining is not None else None,
    )


class BaseSolver:
    kind: str = ""

    def __init__(self, sandbox: Any = None) -> None:
        self.sandbox = sandbox

    def can_verify(self, session: QuestionSession, fast_cand: Candidate | None) -> bool:
        return session.safe_remaining_ms() > 50.0

    async def fast(self, session: QuestionSession) -> Candidate | None:
        raise NotImplementedError

    async def verify(self, session: QuestionSession) -> Candidate | None:
        return None


class ArcSolver(BaseSolver):
    kind = "arc"

    def __init__(
        self,
        sandbox: Any = None,
        *,
        program_search_fn: Callable[[QuestionSession, list[tuple], list[list[int]]], Awaitable[Candidate | None]] | None = None,
        d4_vote_fn: Callable[[QuestionSession, list[tuple], list[list[int]]], Awaitable[Candidate | None]] | None = None,
        search_budget_s: float = 4.0,
    ) -> None:
        super().__init__(sandbox=sandbox)
        # Extension hooks for W7-B (Program Search + progressive D4 transform voting).
        self.program_search_fn = program_search_fn
        self.d4_vote_fn = d4_vote_fn
        self.search_budget_s = max(0.0, float(search_budget_s))

    async def fast(self, session: QuestionSession) -> Candidate | None:
        raw_prompt = session.state.get("prompt", "")
        pairs, test_inp = None, None
        regex, max_tokens = None, 512
        try:
            pairs, test_inp = _parse_arc_examples(raw_prompt)
            regex = _grid_regex(pairs, test_inp)
            max_tokens = _grid_budget(pairs, test_inp)
        except (ValueError, TypeError, json.JSONDecodeError):
            pass

        prompt = pp.build_arc_grid_prompt(raw_prompt)
        req = GenerationRequest(prompt, max_tokens=max_tokens, regex=regex)
        res = await session.call_generate(req)
        if res is None:
            return None
        cleaned = _clean_output(res.text)
        try:
            grid = pp.compact_to_grid(cleaned)
            official = pp.grid_to_official_json(grid)
            return Candidate(
                answer=official,
                confidence=0.60,
                valid=True,
                source="arc_fast_grid",
                completed_at=time.monotonic(),
                meta={"has_examples": pairs is not None, "compact": cleaned},
            )
        except (ValueError, TypeError):
            return Candidate(
                answer=cleaned,
                confidence=0.05,
                valid=False,
                source="arc_fast_invalid",
                completed_at=time.monotonic(),
                meta={"has_examples": pairs is not None},
            )

    async def verify(self, session: QuestionSession) -> Candidate | None:
        from harness.arc_search import ARC_DEADLINE

        started = time.monotonic()
        raw_prompt = session.state.get("prompt", "")
        try:
            pairs, test_inp = _parse_arc_examples(raw_prompt)
        except (ValueError, TypeError, json.JSONDecodeError):
            return None

        arc_budget = min(4.0, self.search_budget_s or 4.0)
        if on("ARC_DSL_V2") and self.search_budget_s == 4.0:
            arc_budget = hybrid.verification_budget(session, 4., 6.8)
        if v9.trial("ARC_CROSS_BUDGET"):
            arc_budget = v9.remaining(session, 9.2)
        arc_deadline = started + arc_budget

        def _remaining_arc_s() -> float:
            rem_cap = arc_deadline - time.monotonic()
            rem_sess = session.safe_remaining_ms() / 1000.0
            return min(rem_cap, rem_sess)

        async def _run_hook(hook):
            rem_s = _remaining_arc_s()
            deadline = arc_deadline
            if (hook is self.program_search_fn and self.d4_vote_fn is not None
                    and (os.getenv("V7_ARC_BATCH") == "1" or v9.trial("ARC_CROSS_BUDGET")) and rem_s > 0.05):
                from harness import trace_log as audit

                # One parallel 256-token program round vs. two four-view grid rounds.
                # Bound this proxy to leave room for both prompt and sandbox latency.
                grid_cost = 2 * _grid_budget(pairs, test_inp)
                reserve = rem_s * min(0.60, max(0.35, grid_cost / (256 + grid_cost)))
                rem_s -= reserve
                deadline = min(deadline, time.monotonic() + rem_s)
                audit.emit("arc_budget", program_ms=round(1000 * rem_s), d4_reserve_ms=round(1000 * reserve))
            if rem_s <= 0.05:
                return None
            # Keep the three-argument hook API without changing the live session deadline.
            token = ARC_DEADLINE.set(deadline)
            try:
                return await asyncio.wait_for(hook(session, pairs, test_inp), timeout=rem_s)
            except asyncio.TimeoutError:
                return None
            finally:
                ARC_DEADLINE.reset(token)

        if self.program_search_fn is not None:
            cand = await _run_hook(self.program_search_fn)
            if cand is not None and cand.valid:
                return cand

        # The program search already includes the greedy prompt.
        rem_s = _remaining_arc_s()
        if self.program_search_fn is None and self.sandbox is not None and rem_s > 0.05:
            prog_prompt = pp.build_arc_program_prompt(raw_prompt)
            try:
                res = await asyncio.wait_for(
                    session.call_generate(GenerationRequest(prog_prompt, max_tokens=256)),
                    timeout=rem_s,
                )
            except asyncio.TimeoutError:
                res = None
            if res is not None:
                program = pp.strip_markdown_fences(_clean_output(res.text))
                violation = check_ast_compliance(program) if program else "Empty program"
                sandbox_timeout = min(2.0, _remaining_arc_s())
                if not violation and sandbox_timeout > 0.05:
                    try:
                        result = await asyncio.wait_for(
                            asyncio.to_thread(self.sandbox.run_arc_program, program, pairs, test_inp, sandbox_timeout),
                            timeout=sandbox_timeout,
                        )
                    except asyncio.TimeoutError:
                        result = {}
                    if result.get("status") == "done" and result.get("passed") == len(pairs):
                        try:
                            compact = pp.grid_to_compact(result["test_output"])
                            official = pp.grid_to_official_json(pp.compact_to_grid(compact))
                            # Verified 100%-train-example program: return immediately, NEVER overwrite with D4.
                            return Candidate(
                                answer=official,
                                confidence=0.95,
                                valid=True,
                                source="arc_verify_program",
                                completed_at=time.monotonic(),
                                meta={"passed": result["passed"], "total": len(pairs), "program": program},
                            )
                        except (ValueError, TypeError):
                            pass

        # W7-B/W8-ARC plug-in hook: progressive D4 transform voting (only when no program passed).
        if self.d4_vote_fn is not None:
            cand = await _run_hook(self.d4_vote_fn)
            if cand is not None and cand.valid:
                return cand

        return None


def _picture_initial(state):
    """Parse the public hint as a character, never as a token or part of the question."""
    hint = (state.get("hint") or "").strip()
    marker = re.search(r"(?:首字(?:提示)?|首个字|第一个?字)\s*", hint)
    if marker:
        # Consume the copula separately so a following colon cannot make the
        # regex backtrack and reinterpret 是 or 为 as the indicated character.
        hint = re.sub(r"^(?:是|为)\s*", "", hint[marker.end():])
    else:
        hint = re.sub(r"^提示\s*[:：]", "", hint)
    hint = hint.strip(" \t\r\n：:「」『』“”‘’\"'【】《》。.!！")
    return hint if re.fullmatch(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]", hint) else ""


def _picture_matches(state, answer):
    return answer.startswith(_picture_initial(state)) and (
        not on("PIC_V2") or checks.valid_short(state.get("prompt",""),answer))


class PictureSolver(BaseSolver):
    kind = "picture"

    def can_verify(self, session: QuestionSession, fast_cand: Candidate | None) -> bool:
        if session.safe_remaining_ms() <= 50.0:
            return False
        if (not fast_cand or not fast_cand.valid or fast_cand.confidence < 0.70
                or session.is_excluded(fast_cand.answer)
                or not _picture_matches(session.state, fast_cand.answer)):
            return True
        return ((on("PIC_V2") or os.getenv("V7_PICTURE_ALT") == "1") and fast_cand.source == "picture_fast"
                and session.safe_remaining_ms() > 800)

    @staticmethod
    def _prompt(session):
        prompt = pp.build_picture_prompt(session.state.get("prompt", ""))
        initial = _picture_initial(session.state)
        if initial:
            prompt += f"\n答案必须以「{initial}」开头。"
        # Wrong answers are untrusted data. Pass only compact answer-like text,
        # never an entire event, a multiline instruction or a previous question.
        wrong = getattr(session, "wrong_answers", ()) or sorted(session.excluded_answers)
        short = [w for w in wrong if re.fullmatch(r"[\w· ，、。!！?？.\-]{1,32}", w)]
        if short:
            prompt += "\n以下候选已判错，请另猜，不能重复：" + json.dumps(short[-2:], ensure_ascii=False)
        return prompt

    async def _attempt(self, session, stage, instruction, *, constrained=False):
        from harness import trace_log as audit
        initial = _picture_initial(session.state)
        pattern = initial + r"[^\r\n]{0,31}" if (constrained or on("PIC_V2")) and initial else None
        img=session.state.get("image") or None
        focused=False
        gen=session.generation_id
        if stage=="alternate" and img and os.getenv('V71_IMAGES')=='1' and os.getenv('V82_VIEW')!='1':
            prompt=session.state.get('prompt','')
            known=session.best_candidate()
            if flexible.needs_picture_zoom(prompt,known.answer if known else ''):
                view=await review_view(session,'picture','requested_detail',time.monotonic()+.65)
                if not session.is_current(gen) or session.opponent_active:return None
                if view:
                    img,caption=view
                    focused=True
                    instruction=caption+flexible.picture_instruction(prompt)
        size = v9.length(session.state.get("prompt", "")) if v9.enabled("PIC_LEN_CHECK") else None
        if size:
            instruction += f"核对图中位置、数量和谐音，仅答{size}个汉字。"
            pattern = (initial or "") + rf"[一-鿿]{{{size-len(initial or '')}}}"
        request = GenerationRequest(self._prompt(session) + "\n" + instruction,
                                    image=img, max_tokens=32, regex=pattern)
        if stage == "fast" and img and consistency.active(session, "PIC_TTA", 2500):
            result = await consistency.picture(session, request, _clean_output)
        else:
            result = await session.call_generate(request)
        if focused:
            note(session,'visual_result',task='picture',status='ok' if result else 'no_return',request=request.request_id)
        if result is None:
            return None
        cleaned = _clean_output(result.text or "")
        answer = cleaned.splitlines()[0].strip(" \t「」『』“”‘’\"'《》。") if cleaned else ""
        if size:
            answer = v9.repair(answer, size)
        status = "accepted"
        if not answer:
            status = "empty"
        elif not (answer.startswith(initial or "") if stage == "fast" else _picture_matches(session.state, answer)):
            status = "initial_conflict"
        elif session.is_excluded(answer):
            status = "excluded"
        audit.emit("picture_check", stage=stage, request=request.request_id, status=status,
                   hint_parsed=bool(initial), constrained=bool(pattern),
                   excluded_count=len(session.excluded_answers))
        return answer if status == "accepted" else None

    async def fast(self, session: QuestionSession) -> Candidate | None:
        answer = await self._attempt(session, "fast", "只输出最简答案。")
        # The help policy runs before Verify. After a public miss, try a
        # different reading before spending a free hint on a repeated answer.
        if (not answer and session.excluded_answers and not session.state.get("hint")
                and session.safe_remaining_ms() > 50 and not session.is_purged):
            answer = await self._attempt(session, "reguess", "换一种字形、谐音或位置解释，只写新的答案。")
            if answer:
                return Candidate(answer, 0.72, True, "picture_reguess", time.monotonic(),
                                 {"repaired": True, "verify_decision": "reguess"})
        if not answer:
            return None
        return Candidate(answer, 0.72, True, "picture_fast", time.monotonic(),
                         {"think_overflow": False})

    async def verify(self, session: QuestionSession) -> Candidate | None:
        best = session.best_candidate()
        if not self.can_verify(session, best):
            return None
        if (best and best.valid and best.confidence >= 0.70 and not session.is_excluded(best.answer)
                and _picture_matches(session.state, best.answer)):
            return await self._compare(session, best)
        for i, instruction in enumerate(("直接回答，不解释。", "重新核对图中文字、位置与谐音，换一个符合题意的短答案。")):
            if session.safe_remaining_ms() <= 50 or session.is_purged:
                break
            answer = await self._attempt(session, f"repair_{i+1}", instruction, constrained=True)
            if answer:
                return Candidate(answer, 0.75, True, "picture_verify_recheck", time.monotonic(),
                                 {"repaired": True, "verify_decision": f"repair_{i+1}"})
            if not (_picture_initial(session.state) or session.excluded_answers):
                break
        return None

    async def _compare(self, session, best):
        """Experimental image reranking. Require support in both orders, with abstention."""
        alt = await self._attempt(session, "alternate",
                                  "按图中可见字形、数量、位置和谐音重新解题，只写一个最符合题意的答案。",
                                  constrained=True)
        votes = []
        if os.getenv("V76_PICTURE")=="1" and not _picture_initial(session.state):
            from harness.review_roles import alternative
            alt=await alternative(session,best,alt,self._prompt(session),"picture")
        second=alt
        if native_gate.active('picture')and not _picture_initial(session.state):
            alt=await native_gate.revise(session,"picture",best,alt)
        if on("PIC_V2"):
            pool=list(dict.fromkeys(a for a in (best.answer,second,alt) if a and
                       not session.is_excluded(a) and _picture_matches(session.state,a)))
            if len(pool)==3:
                winners=[]
                for order in (pool,pool[::-1]):
                    if session.safe_remaining_ms()<150:break
                    q=self._prompt(session)+"\n选择符合全部线索的一项。"+''.join(
                        f"\n{k}. {a}" for k,a in zip("ABC",order))+"\nD. 证据不足\n"+pp.ANSWER_TRIGGER
                    score=await session.call_score(q,pp.QWEN35_TOKEN_IDS["math_choice"][:4],session.state.get("image") or None)
                    if not score or len(score.probs)!=4:break
                    p=score.probs
                    i=max(range(4),key=p.__getitem__)
                    if i==3 or p[i]-sorted(p)[-2]<.2:break
                    winners.append(order[i])
                chosen=winners[0] if len(winners)==2 and winners[0]==winners[1] else best.answer
                return Candidate(chosen,best.confidence,True,"picture_alt_review",time.monotonic(),
                                 {"orders":winners,"replaced_c0":chosen!=best.answer})
            alt=next((a for a in pool if a!=best.answer),best.answer)
        decision = "same" if alt == best.answer else "invalid"
        if alt and alt != best.answer:
            decision = "keep"
            for left, right, index in ((best.answer, alt, 1), (alt, best.answer, 0)):
                if session.safe_remaining_ms() <= 150 or session.is_purged:
                    break
                prompt = (self._prompt(session) + "\n根据图片核对哪个答案符合全部线索。"
                          f"\nA. {left}\nB. {right}\nC. 证据不足\n" + pp.ANSWER_TRIGGER)
                score = await session.call_score(prompt, pp.QWEN35_TOKEN_IDS["math_choice"][:3],
                                                 session.state.get("image") or None)
                if score is None:
                    break
                p = score.probs
                votes.append({"alternate_index": index, "margin": p[index] - max(p[1-index], p[2])})
            if len(votes) == 2 and min(v["margin"] for v in votes) >= 0.20:
                decision = "replace"
        selected = alt if decision == "replace" else best.answer
        if session.is_excluded(selected) or not _picture_matches(session.state, selected):
            return None
        return Candidate(selected, best.confidence, True, "picture_alt_review", time.monotonic(),
                         {"verify_decision": decision, "attempts": votes,
                          "replaced_c0": decision == "replace"})


class PoemSolver(BaseSolver):
    kind = "poem"

    async def fast(self, session: QuestionSession) -> Candidate | None:
        from harness.poem_anchor import fit_missing

        raw_prompt = session.state.get("prompt", "")
        skel = pp.extract_poem_skeleton(raw_prompt)
        prompt = pp.build_poem_prompt(raw_prompt)
        cap = min(512, max(24, skel.missing_count * 3))
        target = consistency.reverse_target(raw_prompt, skel) if consistency.active(
            session, "POEM_REV_VERIFY", 3000) else ""
        if target:
            if not skel.missing_count:
                prompt = raw_prompt
            res = await consistency.poem(session, prompt, cap, target, skel.missing_count, _clean_output)
        else:
            res = await session.call_generate(GenerationRequest(prompt, max_tokens=cap))
        if res is None:
            return None
        cleaned = _clean_output(res.text)
        chars = pp.strip_non_cjk(cleaned)
        if target and not skel.missing_count:
            if not chars or len(chars) > 16 or session.is_excluded(chars):
                return None
            return Candidate(chars, .78, True, "poem_fast", time.monotonic(), {})
        filled = fit_missing(raw_prompt, chars, skel.missing_count)
        echo = len(chars) > skel.missing_count
        meta = dict(missing_count=skel.missing_count, attempts=[dict(
            length=len(chars), expected=skel.missing_count, finish=getattr(res, "finish_reason", None),
            aligned=echo and filled is not None)])
        if filled is not None:
            restored = pp.reconstruct_poem(raw_prompt, filled)
            if session.is_excluded(restored):
                return None
            return Candidate(
                answer=restored,
                confidence=0.70 if echo else 0.78,
                valid=True,
                source="poem_fast_aligned" if echo else "poem_fast",
                completed_at=time.monotonic(),
                meta=dict(meta, missing_chars=filled, repaired=echo),
            )
        return Candidate(
            answer=cleaned,
            confidence=0.10,
            valid=False,
            source="poem_fast_length_mismatch",
            completed_at=time.monotonic(),
            meta=meta,
        )

    async def verify(self, session: QuestionSession) -> Candidate | None:
        best = session.best_candidate()
        mode = os.getenv("V6_VERSE_MODE", "")
        if mode in ("clauses", "forward", "anchor", "title"):
            from harness.verse_recall import choose
            extra = await choose(session, best, mode)
            if extra is not None:
                return extra
        # Fast Poem already passed exact character-length check -> keep immediately (zero extra latency).
        if best is not None and best.valid:
            return None

        from harness import trace_log as audit
        from harness.poem_anchor import fit_missing

        raw_prompt = session.state.get("prompt", "")
        skel = pp.extract_poem_skeleton(raw_prompt)
        prompt = pp.build_poem_prompt(raw_prompt)
        cap = min(512, max(24, skel.missing_count * 3))

        # Keep the trained missing-character protocol. Restrict speculative
        # work to this question and leave enough time to return a valid repair.
        width = max(1, min(3, int(os.getenv("V6_POEM_WIDTH", "1"))))
        slots = asyncio.Semaphore(min(width, session.max_inflight))
        candidates = {}
        echoes = {}
        attempts = []

        async def repair(idx, temp, hint):
            async with slots:
                if session.safe_remaining_ms() <= 40:
                    return
                # Reuse the final repair slot. The other two remain free of grammar constraints.
                regex = None
                if idx == 2 and skel.missing_count <= cap and session.safe_remaining_ms() > 250:
                    regex = "[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002a6df]{%d}" % skel.missing_count
                req = _make_generation_request(
                    prompt + hint.format(n=skel.missing_count), max_tokens=cap, temperature=temp, regex=regex)
                try:
                    res = await session.call_generate(req)
                    if res is None:
                        attempts.append(dict(index=idx, status="no_reply", constrained=bool(regex)))
                        return
                    chars = pp.strip_non_cjk(_clean_output(res.text))
                    log = dict(index=idx, finish=getattr(res, "finish_reason", None),
                               length=len(chars), expected=skel.missing_count, constrained=bool(regex))
                    attempts.append(log)
                    echo = len(chars) > skel.missing_count
                    chars = fit_missing(raw_prompt, chars, skel.missing_count)
                    if chars is None:
                        log["status"] = "length"
                        return
                    restored = pp.reconstruct_poem(raw_prompt, chars)
                    if session.is_excluded(restored):
                        log["status"] = "excluded"
                        return
                    pool = echoes if echo else candidates
                    if restored in pool:
                        log["status"] = "duplicate"
                        return
                    log["status"] = "aligned" if echo else "valid"
                    pool[restored] = (idx, Candidate(
                        answer=restored, confidence=0.82, valid=True, source="poem_verify_repair",
                        completed_at=time.monotonic(), meta=dict(missing_count=skel.missing_count,
                            missing_chars=chars, temperature=temp, attempts=attempts, repaired=echo)))
                except Exception as exc:
                    attempts.append(dict(index=idx, status=type(exc).__name__, constrained=bool(regex)))

        tasks = [asyncio.create_task(repair(i, t, h))
                 for i, (t,h) in enumerate(zip(_POEM_RERANK_TEMPS, _POEM_RERANK_HINTS))]
        try:
            pending = set(tasks)
            while pending and session.safe_remaining_ms() > 40:
                done, pending = await asyncio.wait(
                    pending, timeout=(session.safe_remaining_ms()-40)/1000,
                    return_when=asyncio.FIRST_COMPLETED)
                if not done or (candidates and os.getenv("V6_POEM_EARLY") == "1"):
                    break
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        valid = [c for _,c in sorted((candidates or echoes).values())]
        if not valid:
            audit.emit("poem_repair", outcome="no_candidate", missing_count=skel.missing_count,
                       attempts=attempts)
            return None
        if (len(valid) == 1 or getattr(session.backend, "tokenizer", None) is None
                or session.safe_remaining_ms() <= 50):
            return valid[0]

        # Score on identical token boundaries. Never expose the scored suffix
        # in the reverse prompt. Refuse partial score sets and fall back.
        reverse = os.getenv("V6_POEM_REVERSE") == "1" and skel.has_prefix_blanks
        body = "\n".join(skel.body_lines)
        cut = max(i for i,ch in enumerate(body) if ch in pp.UNDERSCORE_CHARS) + 1
        visible = pp.strip_non_cjk(body[cut:])
        async def score_batch():
            chars = [c.meta["missing_chars"] for c in valid]
            prompts = [prompt] * len(valid)
            continuations = chars.copy()
            if reverse and visible:
                masked = "".join("_" if pp.strip_non_cjk(ch) else ch for ch in body[cut:])
                prompts += [pp.build_poem_prompt(c.answer[:cut] + masked) for c in valid]
                continuations += [visible] * len(valid)
            batch = await session.call_score_continuation(prompts, continuations)
            if batch is None or len(batch.sequences) != len(continuations):
                raise ValueError("partial continuation batch")
            scores = [seq.total_logprob / len(cont)
                      for seq, cont in zip(batch.sequences, continuations)]
            if not all(map(math.isfinite, scores)):
                raise ValueError("invalid score")
            if len(scores) > len(valid):
                return [a+b for a,b in zip(scores[:len(valid)], scores[len(valid):])]
            return scores

        try:
            scores = await asyncio.wait_for(score_batch(),
                                            max(0, (session.safe_remaining_ms()-25)/1000))
        except Exception:
            return valid[0]
        idx = max(range(len(valid)), key=scores.__getitem__)
        chosen = valid[idx]
        return Candidate(chosen.answer, 0.86, True, "poem_verify_rerank", time.monotonic(),
                         dict(chosen.meta, score_per_character=scores[idx], candidates_valid=len(valid)))


class RiddleSolver(BaseSolver):
    kind = "riddle"

    @staticmethod
    def _attempted(session: QuestionSession, source: str) -> bool:
        # Exclusions only grow within a question. A new verdict permits a new prompt.
        return any(c.source == source and c.meta.get("excluded_count") == len(session.excluded_answers)
                   for c in session.candidates)

    def can_verify(self, session: QuestionSession, fast_cand: Candidate | None) -> bool:
        if session.safe_remaining_ms() <= 50.0:
            return False
        best = fast_cand or session.best_candidate()
        if not best or not best.valid or session.is_excluded(best.answer):
            return not self._attempted(session, "riddle_verify_retry")
        return ((v9.enabled("RIDDLE_COT") or os.getenv("V7_RIDDLE_ALT") == "1") and best.source == "riddle_fast"
                and not session.excluded_answers and session.safe_remaining_ms() > 500.0)

    @staticmethod
    async def _answer(session: QuestionSession, prompt: str) -> str | None:
        res = await session.call_generate(GenerationRequest(prompt, max_tokens=32))
        if res is None:
            return None
        cleaned = _clean_output(res.text or "")
        return cleaned.splitlines()[0].strip() if cleaned else ""

    async def _generate(self, session: QuestionSession, *, retry: bool) -> Candidate | None:
        source = "riddle_verify_retry" if retry else "riddle_fast"
        if self._attempted(session, source):
            return None
        prompt = pp.build_riddle_prompt(session.state.get("prompt", "")) + "\n只输出最简答案。"
        count = len(session.excluded_answers)
        if count:
            wrong = getattr(session, "wrong_answers", None) or sorted(session.excluded_answers)
            # Only quote short public guesses. Never append a free-form opponent message.
            short = [s for s in wrong if re.fullmatch(r"[\w· +.-]{1,48}", s)]
            if short:
                prompt += "\n已判错的答案：" + json.dumps(short[-3:], ensure_ascii=False)
            prompt += "\n请给出不同的答案。"
        if retry:
            prompt += "\n注意谐音、双关和隐藏前提。" if count else "\n直接回答，不解释。"
        answer = await self._answer(session, prompt)
        if answer is None:
            return None
        excluded = bool(answer) and session.is_excluded(answer)
        valid = bool(answer) and not excluded
        # Keep the normalized first line. Length hints constrain alternates only.
        # Empty rejected values so even a caller that ignores valid cannot submit one.
        decision = "retry" if retry else "fast"
        confidence = 0.72 if retry else 0.68
        if not valid:
            decision = "excluded" if excluded else "empty"
        return Candidate(answer if valid else "", confidence if valid else 0.05, valid, source, time.monotonic(),
                         {"excluded_count": count, "verify_decision": decision})

    async def fast(self, session: QuestionSession) -> Candidate | None:
        return await self._generate(session, retry=False)

    async def verify(self, session: QuestionSession) -> Candidate | None:
        best = session.best_candidate()
        if not self.can_verify(session, best):
            return None
        if not best or not best.valid:
            return await self._generate(session, retry=True)

        # Opt-in experiment. Require evidence for the same answer in both label orders.
        prompt = pp.build_riddle_prompt(session.state.get("prompt", ""))
        compact = v9.enabled("RIDDLE_COT")
        if compact:
            question = prompt + "\n①默查谐音、拆字、字面反转。②核对全部线索，只写1至6字答案。"
            try:
                reply = await asyncio.wait_for(session.call_generate(GenerationRequest(
                    question, max_tokens=25, stop=("\n",))), min(.65, session.safe_remaining_ms()/1000-.2))
            except asyncio.TimeoutError:
                return None
            alt = _clean_output(reply.text).strip() if reply else ""
            if not re.fullmatch(r"[一-鿿A-Za-z0-9]{1,6}", alt):
                return None
        else:
            alt = await self._answer(session, prompt + "\n注意汉语谐音、歧义和隐藏前提。只输出一个最短答案。")
        if alt is None:
            return None
        first = best.answer
        if not compact and os.getenv("V76_RIDDLE")=="1":
            from harness.review_roles import alternative
            alt=await alternative(session,best,alt,prompt,"riddle")
        if not compact and not on("RIDDLE_V2") and native_gate.active():
            alt=await native_gate.revise(session,"riddle",best,alt)
        if on("RIDDLE_V2") and not checks.valid_short(session.state.get("prompt",""),alt):alt=None
        conflict = bool(alt) and alt.casefold() != first.casefold() and not session.is_excluded(alt)
        meta = {"conflict": conflict, "verify_decision": "keep_fast", "origins": {first: ["fast"]}}
        if conflict:
            meta["origins"][alt] = ["alternate"]
            ids = pp.QWEN35_TOKEN_IDS["math_choice"][:2]
            margins = []
            for a, b, index in ((first, alt, 1), (alt, first, 0)):
                if session.safe_remaining_ms() <= 100.0:
                    break
                question = (prompt + "\n哪个答案更符合全部线索和双关？只选 A 或 B。"
                            + f"\nA. {a}\nB. {b}\n" + pp.ANSWER_TRIGGER)
                score = await session.call_score(question, ids)
                if score is None:
                    return None
                margins.append(score.probs[index] - score.probs[1 - index])
            if len(margins) == 2:
                meta["margin"] = min(margins)
                if all(m >= 0.25 for m in margins) and not session.is_excluded(alt):
                    meta["verify_decision"] = "swap_agree"
                    return Candidate(alt, 0.78, True, "riddle_verify_rerank", time.monotonic(), meta)
        if session.is_excluded(first):
            return None
        return Candidate(first, best.confidence, True, "riddle_verify_rerank", time.monotonic(), meta)


class MathSolver(BaseSolver):
    kind = "math"

    def __init__(
        self,
        sandbox: Any = None,
        *,
        math_multi_calc: bool = False,
        math_help_fusion: bool = True,
    ) -> None:
        super().__init__(sandbox=sandbox)
        self.math_multi_calc = bool(math_multi_calc)
        self.math_help_fusion = bool(math_help_fusion)

    async def fast(self, session: QuestionSession) -> Candidate | None:
        raw_prompt = session.state.get("prompt", "")
        image = session.state.get("image") or None
        hint = session.state.get("hint") or ""

        # Helped A-D choice mode (pk_agent.py requirement when state["hint"] is non-empty).
        if hint:
            prompt = pp.build_math_choice_prompt(raw_prompt, hint)
            token_ids = pp.QWEN35_TOKEN_IDS["math_choice"]
            scores = await session.call_score(prompt, token_ids, image)
            if scores is None:
                return None
            labels = pp.MATH_CHOICE_LABELS
            probs_by_label = {label: float(p) for label, p in zip(labels, scores.probs)}
            meta: dict[str, Any] = {"mode": "choice", "label_scores": probs_by_label}

            if self.math_help_fusion and session.math_numeric_evidence:
                fusion = fuse_math_help_evidence(hint, session.math_numeric_evidence, probs_by_label)
                meta["original_scores"] = dict(probs_by_label)
                meta["fused"] = bool(fusion.get("fused"))
                meta["fusion_reason"] = fusion.get("reason")
                if fusion.get("fused"):
                    probs_by_label = {k: float(v) for k, v in fusion["probs"].items()}
                    meta["label_scores"] = probs_by_label
                    if "evidence_target" in fusion:
                        meta["evidence_target"] = fusion["evidence_target"]

            order = sorted(
                (label for label in labels if not session.is_excluded(label)),
                key=lambda l: probs_by_label[l],
                reverse=True,
            )
            chosen = order[0] if order else labels[scores.top1 - token_ids[0]]
            return Candidate(
                answer=chosen,
                confidence=probs_by_label.get(chosen, 0.5),
                valid=True,
                source="math_choice_fast",
                completed_at=time.monotonic(),
                meta=meta,
            )

        prompt = f"{pp.PREFIXES['math']}\n{raw_prompt}\n{pp.ANSWER_TRIGGER}"
        res = await session.call_generate(GenerationRequest(prompt, image=image, max_tokens=32))
        if res is None:
            return None
        num = _strict_numeric(res.text)
        return Candidate(
            answer=num if num else _clean_output(res.text),
            confidence=0.70 if num else 0.05,
            valid=bool(num),
            source="math_fast" if num else "math_fast_invalid",
            completed_at=time.monotonic(),
            meta={"mode": "numeric"},
        )

    def rerank_with_exclusions(self, session: QuestionSession) -> list[Candidate] | None:
        if not session.state.get("hint"):
            return None
        for cand in reversed(session.candidates):
            scores = cand.meta.get("label_scores")
            if isinstance(scores, dict):
                remaining = [l for l in pp.MATH_CHOICE_LABELS if not session.is_excluded(l)]
                if not remaining:
                    return []
                best_label = max(remaining, key=lambda l: float(scores.get(l, 0.0)))
                return [
                    Candidate(
                        answer=best_label,
                        confidence=float(scores.get(best_label, 0.0)),
                        valid=True,
                        source="math_choice_rerank",
                        completed_at=time.monotonic(),
                        meta=dict(cand.meta),
                    )
                ]
        return None

    async def verify(self, session: QuestionSession) -> Candidate | None:
        if session.state.get("hint") or self.sandbox is None:
            return None
        raw_prompt = session.state.get("prompt", "")
        image = session.state.get("image") or None

        high = v9.trial("MATH_HIGH_BUDGET")
        if self.math_multi_calc or high:
            from harness import trace_log as audit

            generation = session.generation_id
            fast_cand = session.numeric_first
            has_valid_fast = fast_cand is not None and fast_cand.valid and fast_cand.meta.get("mode") == "numeric"
            fast_val = fast_cand.answer if has_valid_fast else ""
            budget_s = min(4., max(0., session.safe_remaining_ms()/1000))
            if on("MATH_V2") and on("FLEX_BUDGET"):
                # A short numeric answer does not measure two rounds of Python generation.
                rate = max(1., getattr(session, "v8_speed", 70.))
                normal = min(6.5, max(4., 320 / rate + 1.)) if flexible.enabled() else 4.
                budget_s = hybrid.verification_budget(session, normal, 6.5)
            if high:
                budget_s = v9.remaining(session, 9.)
                if budget_s <= 0:
                    return None
            deadline=time.monotonic()+budget_s
            cache={};script_text=[]

            async def _gen_many(specs: list[dict[str, Any]]) -> list[str | None]:
                reqs = [
                    _make_generation_request(
                        s["prompt"],
                        max_tokens=int(s.get("max_tokens", 160)),
                        image=s.get("image"),
                        temperature=float(s.get("temperature", 0.0)),
                    )
                    for s in specs
                ]
                # The original planner expects four slots and accumulates script_text.
                if specs and (specs[0].get("self_repair") or
                              specs[0].get("verified_tta") and v9.trial("MATH_VERIFIED_TTA")):
                    results = await session.call_generate_many(reqs, timeout_s=max(0, deadline - time.monotonic()))
                    return [r.text if r is not None else None for r in results]
                if flexible.enabled() and not high:
                    values=await flexible.math_paths(session,reqs,specs,fast_val,deadline,_eval_calc)
                    script_text.extend(values)
                    return values
                for i,req in enumerate(reqs):
                    audit.emit("calc_link",slot=i,request=req.request_id,view="full",limit=req.max_tokens,
                               temperature=req.temperature,prompt_sha=audit.digest(req.prompt))
                audit.emit("branch_plan",fixed=True,original=True,view="parallel",reason="full_batch",skipped=[])
                # Return finished branches before the outer CALC deadline cancels the batch.
                timeout = max(0., deadline - time.monotonic() - 1.) if high else budget_s
                results = await session.call_generate_many(reqs, timeout_s=timeout)
                script_text.extend(r.text if r is not None else None for r in results)
                if not high and v9.enabled("MATH_CALC_RETRY"):
                    retry = await v9.retry(session, results, deadline, _eval_calc)
                    if retry:
                        script_text[next(i for i,r in enumerate(results) if v9.incomplete(r))] = retry
                return list(script_text)

            async def _eval_calc(code: str, timeout_s: float) -> dict[str, Any]:
                if flexible.enabled() and code in cache:
                    audit.emit("calc_sandbox",status="cached",code_hash=audit.digest(code))
                    return cache[code]
                r = await asyncio.to_thread(self.sandbox.eval_math_calc, code, timeout_s)
                audit.emit("calc_sandbox",status=r.get("status"),code_hash=audit.digest(code),
                           error_type=r.get("error_type"),elapsed=r.get("elapsed_ms"))
                if r.get("status") == "done":
                    value=r.get("result")
                    if os.getenv("V71_EXACT")=="1":
                        exact=exact_check.exact_integer(code,value)
                        if exact is not None:
                            note(session,"exact_number",rule="rational_certificate",code_hash=audit.digest(code))
                            value=exact
                    cache[code]={"value":value}
                    return cache[code]
                if v9.trial("MATH_SELF_REPAIR"):
                    return {"value": None, "error": r.get("error") or r.get("error_type")}
                return {"value": None}

            res = await run_math_multi_calc(
                raw_prompt,
                image,
                fast_val,
                has_valid_fast,
                _gen_many,
                _eval_calc,
                budget_s=budget_s,
            )
            if not session.is_current(generation):
                return None
            if high:
                if not res.get("majority") and res.get("source") != "math_self_repair":
                    return None
                return Candidate(answer=str(res["chosen"]), valid=True, confidence=.96,
                                 source="math_multi_calc:" + res["source"],
                                 completed_at=time.monotonic(), meta=dict(mode="numeric", clusters=res["clusters"]))
            evidence = list(res.get("numeric_evidence") or [])
            session.math_numeric_evidence = evidence
            if os.getenv("V71_EXACT")=="1":
                res=exact_check.preserve_fast(res,fast_val)
                if res.get("exact_fast"):note(session,"exact_number",rule="same_cluster_fast")
            initial_decision = res.get("source")
            initial_confidence = res.get("confidence")
            if os.getenv("V74_NUMERIC")=="1":
                from harness import quantities
                res=quantities.propose(session,res,script_text)
            if os.getenv("V78_EVIDENCE")=="1":
                from harness import numeric_evidence
                res=numeric_evidence.propose(session,res,script_text)
            if os.getenv("V7_MATH_FACTS") == "1":
                from harness.fact_calc import propose
                res = await propose(session, res)
            if any(os.getenv(k)=="1"for k in ("V80_ORDER","V80_RECALC","V80_BOTH")) and session.is_current(generation):
                from harness.tie_review import review
                mode="both" if os.getenv("V80_BOTH")=="1" else "vote" if os.getenv("V80_ORDER")=="1" else "recalc"
                res=await review(session,res,fast_val,deadline,_eval_calc,script_text,mode)
            if not res.get("facts_verified") and os.getenv("V6_NUMERIC_VOTE") == "1":
                from harness.numeric_vote import vote
                res = await vote(session, res)
            if not session.is_current(generation):
                return None
            if on("MATH_V2") and not res.get("facts_verified") and res.get("confidence",0)<.92:
                for answer in [fast_val]+[c["value"] for c in res.get("clusters",[])]:
                    if answer and not session.is_excluded(answer) and checks.backcheck(raw_prompt,answer):
                        res=dict(res,chosen=answer,valid=True,confidence=.94,source="backchecked",facts_verified=True)
                        break
            if native_gate.active('math'):
                res=await native_gate.math(session,res,fast_val)
                if not session.is_current(generation) or session.opponent_active:return None
            chosen = str(res.get("chosen") or "")
            if (on("MATH_V2") and fast_val and chosen != fast_val
                    and res.get("source") == "single_calc:accept_verified_calc"
                    and not res.get("facts_verified") and script_text
                    and any(not text for text in script_text)):
                audit.emit("keep_fast", reason="incomplete_single_calc")
                return None
            counts = [c["distinct_asts"] for c in res.get("clusters") or []]
            proposal = Candidate(
                answer=chosen,
                confidence=float(res.get("confidence", 0.5)),
                valid=bool(res.get("valid")) and bool(chosen),
                source=f"math_multi_calc:{res.get('source', 'unknown')}",
                completed_at=time.monotonic(),
                meta={
                    "mode": "numeric",
                    "conflict": bool(res.get("conflict")),
                    "pre_vote_decision": initial_decision,
                    "pre_vote_confidence": initial_confidence,
                    "verify_decision": res.get("source"),
                    "vote_shape": ":".join(map(str, counts)) or "none",
                    "facts_verified": bool(res.get("facts_verified")),
                    "retryable": not res.get("clusters") and not res.get("facts_verified"),
                    "clusters": list(res.get("clusters") or []),
                    "numeric_evidence_count": len(evidence),
                },
            )
            # This is a proposal, not a submission. Mirror the current session
            # ordering for diagnostics only. The session retains final authority.
            incumbent = session.best_candidate()
            eligible = bool(chosen) and not session.is_excluded(chosen)
            wins = eligible and (incumbent is None or (
                proposal.valid, proposal.confidence, proposal.completed_at
            ) > (incumbent.valid, incumbent.confidence, incumbent.completed_at))
            winner = proposal if wins else incumbent
            projection = {
                "incumbent_source": incumbent.source if incumbent else None,
                "incumbent_confidence": incumbent.confidence if incumbent else None,
                "winner_if_recorded": winner.source if winner else None,
                "proposal_overruled": bool(winner and winner.answer != chosen),
            }
            proposal.meta.update(projection)
            audit.emit("math_selection", **projection, initial_decision=initial_decision,
                       initial_confidence=initial_confidence, decision=res.get("source"),
                       confidence=proposal.confidence, conflict=proposal.meta["conflict"],
                       cluster_sizes=counts)
            return proposal

        calc_prompt = pp.build_math_calc_prompt(raw_prompt)
        res = await session.call_generate(GenerationRequest(calc_prompt, image=image, max_tokens=160))
        if res is None:
            return None
        calc_code = pp.strip_markdown_fences(_clean_output(res.text))
        if not calc_code:
            return None
        result = await asyncio.to_thread(self.sandbox.eval_math_calc, calc_code, 2.0)
        # STRICT PROTECTION: never overwrite a valid Fast candidate with failed/unverified calc.
        if result.get("status") != "done":
            return None
        from harness.math_guard import calc_numeric
        value = calc_numeric(result.get("result"))
        if not value:
            return None
        fast_cand = session.numeric_first
        has_valid_fast = fast_cand is not None and fast_cand.valid and fast_cand.meta.get("mode") == "numeric"
        fast_val = fast_cand.answer if has_valid_fast else ""
        chosen, decision, conf = resolve_math_conflict(raw_prompt, fast_val, calc_code, value)

        # Preserve numeric evidence for potential Help A-D fusion even in single-CALC mode.
        try:
            if has_valid_fast:
                f_fast = float(fast_val)
                if math.isfinite(f_fast):
                    session.math_numeric_evidence.append(
                        {"source": "FAST", "value": fast_val, "float_val": f_fast, "ast_sig": "fast", "guard_flag": None}
                    )
        except (ValueError, TypeError):
            pass
        try:
            f_calc = float(value)
            if math.isfinite(f_calc):
                guard_flag = decision if decision.startswith("reject_") else None
                session.math_numeric_evidence.append(
                    {"source": "CALC0", "value": value, "float_val": f_calc, "ast_sig": "calc0", "guard_flag": guard_flag}
                )
        except (ValueError, TypeError):
            pass

        meta: dict[str, Any] = {
            "mode": "numeric",
            "calc_status": "done",
            "verify_decision": decision,
            "conflict": decision == "accept_verified_calc",
        }
        if decision == "agree_boost":
            source = "math_verify_calc_agree"
        elif decision == "reject_redundant_degrees":
            source = "math_verify_reject_redundant_degrees"
            meta["rejected_calc_value"] = value
            conf = fast_cand.confidence if has_valid_fast else conf
        elif decision == "reject_precision_loss":
            source = "math_verify_reject_precision_loss"
            meta["rejected_calc_value"] = value
            conf = fast_cand.confidence if has_valid_fast else conf
        elif decision == "accept_verified_calc":
            source = "math_verify_calc_override"
            meta["overridden_fast_value"] = fast_val
        elif decision == "accept_calc_no_fast":
            source = "math_verify_calc"
        else:
            source = f"math_verify_{decision}"
        return Candidate(
            answer=chosen,
            confidence=conf,
            valid=bool(chosen),
            source=source,
            completed_at=time.monotonic(),
            meta=meta,
        )


def code_submission(candidate):
    """Keep weak executable code as a last resort without certifying it."""
    if not candidate:
        return ""
    if candidate.valid:
        return candidate.answer
    if (on("CODE_V2") and candidate.meta.get("submitted_ast_valid")
            and candidate.answer.strip() and not check_ast_compliance(candidate.answer)):
        return candidate.answer
    return ""


class CodeSolver(BaseSolver):
    kind = "code"

    def __init__(self, sandbox: Any = None, *, code_codet: bool = False) -> None:
        super().__init__(sandbox=sandbox)
        self.code_codet = bool(code_codet)

    async def _evaluate_code(self, source: str, tests: list[str]) -> tuple[bool, int, str | None]:
        if not source:
            return False, 0, "Empty output"
        violation = check_ast_compliance(source)
        if violation:
            return False, 0, violation
        if not tests or self.sandbox is None:
            return True, 0, None
        result = await asyncio.to_thread(self.sandbox.verify_code, source, tests, 5.0)
        passed = int(result.get("passed", 0))
        total = int(result.get("total", len(tests)))
        if result.get("status") == "done" and total > 0 and passed == total:
            return True, passed, None
        err = result.get("error") or result.get("error_type") or f"{passed}/{total}"
        return False, passed, str(err)

    async def fast(self, session: QuestionSession) -> Candidate | None:
        raw_prompt = session.state.get("prompt", "")
        prompt = pp.build_code_prompt(raw_prompt)
        res = await session.call_generate(GenerationRequest(prompt, max_tokens=384))
        if res is None:
            return None
        raw = res.text.rsplit("</think>", 1)[-1].strip("\r\n") if "</think>" in res.text else res.text.strip("\r\n")
        source, raw_ast_valid, submitted_ast_valid = pp.extract_code_submission_with_meta(raw, raw_prompt)
        tests = _extract_public_code_tests(session.state)
        if not raw_ast_valid:
            valid, passed, err = False, 0, "SyntaxError in raw function body"
        else:
            valid, passed, err = await self._evaluate_code(source, tests)
        if valid and on("CODE_V2"):
            from harness.code_codet import extract_func_signature
            sig=extract_func_signature(raw_prompt)
            if sig:
                err=checks.code_error(source,raw_prompt,sig[0])
                valid=not err
        conf = 0.90 if (valid and tests) else (0.72 if valid else 0.05)
        return Candidate(
            answer=source,
            confidence=conf,
            valid=valid,
            source="code_fast" if valid else "code_fast_invalid",
            completed_at=time.monotonic(),
            meta={
                "ast_error": err,
                "tests_passed": passed,
                "tests_total": len(tests),
                "raw_ast_valid": raw_ast_valid,
                "submitted_ast_valid": submitted_ast_valid,
                "length_cut": getattr(res,"finish_reason",None)=="length",
                "repair_triggered": not raw_ast_valid,
            },
        )

    async def verify(self, session: QuestionSession) -> Candidate | None:
        raw_prompt = session.state.get("prompt", "")
        tests = _extract_public_code_tests(session.state)
        best = session.best_candidate()

        inferred = tests and v9.enabled("CODE_DOCTEST") and not _original_tests(session.state)
        if inferred and (self.sandbox is None or (best and (best.valid or best.meta.get("tests_passed") == len(tests)))):
            return None
        diverse = v9.trial("CODE_DIVERSE_CODET")
        if diverse and tests and best and best.valid and best.meta.get("tests_passed") == len(tests):
            return None
        high = v9.trial("CODE_HIGH_BUDGET")
        debug = v9.trial("CODE_SELF_DEBUG")
        if (self.code_codet or diverse or high or debug) and self.sandbox is not None:
            budget_s = min(4.5, session.safe_remaining_ms()/1000)
            if on("CODE_V2") and on("FLEX_BUDGET"):
                normal = 4.5 if best and best.valid else 10.
                budget_s = hybrid.verification_budget(session, normal, 10.)
            if high:
                budget_s = v9.remaining(session, 21.)
            if debug:
                budget_s = v9.remaining(session, 30.)
            if budget_s <= 0:
                return None
            deadline = time.monotonic() + budget_s
            fast_valid = bool(best is not None and best.valid)

            async def _gen_many(specs: list[dict[str, Any]]) -> list[str | None]:
                if flexible.enabled() and not (high or debug):
                    specs=flexible.code_budget(specs,best,deadline-time.monotonic())
                    note(session,"flex_budget",task="code",mode="incomplete" if best and (not best.valid or best.meta.get("length_cut")) else "standard",
                         limits=[t["max_tokens"] for t in specs],left_ms=round((deadline-time.monotonic())*1000))
                reqs = [
                    _make_generation_request(
                        s["prompt"],
                        max_tokens=int(s.get("max_tokens", 512)),
                        temperature=float(s.get("temperature", 0.0)),
                    )
                    for s in specs
                ]
                reserve = min(1.5, budget_s * .2) if on("CODE_V2") and on("FLEX_BUDGET") else 0.
                if high or debug:
                    reserve = .9 if len(specs) == 1 else min(5., budget_s * .3)
                results = await session.call_generate_many(reqs, timeout_s=max(0., deadline - time.monotonic() - reserve))
                return [r.text if r is not None else None for r in results]

            async def _verify_matrix(
                codes: list[str],
                test_lines: list[str],
                *,
                timeout_s: float = 1.0,
                total_timeout_s: float = 2.5,
            ) -> list[dict[str, Any]]:
                return await asyncio.to_thread(
                    self.sandbox.verify_code_matrix,
                    codes,
                    test_lines,
                    timeout_s=timeout_s,
                    total_timeout_s=total_timeout_s,
                )

            codet_res = await run_codet(
                raw_prompt,
                tests,
                _gen_many,
                _verify_matrix,
                budget_s=budget_s,
                enable_repair=True,
                incumbent=best.answer if fast_valid else None,
            )
            meta = {
                "codet": True,
                "replaced_c0": codet_res.replaced_c0,
                "replace_reason": codet_res.replace_reason,
                "repaired": codet_res.repaired,
                "pass_at_k_proxy": codet_res.pass_at_k_proxy,
                "candidates_count": codet_res.candidates_count,
                "valid_candidates": codet_res.valid_candidates,
                "tests_used": dict(codet_res.tests_used),
                "clusters": list(codet_res.clusters),
                "diagnostics": codet_res.diagnostics,
                "policy": codet_res.diagnostics["policy"],
                "retryable": codet_res.diagnostics["retryable"],
            }
            public_ok = codet_res.diagnostics["public_passed"] == len(tests)
            if fast_valid and not codet_res.replaced_c0:
                # A completed keep decision seals this verification key too.
                return Candidate(best.answer, best.confidence, True, best.source,
                                 time.monotonic(), {**best.meta, **meta})
            if inferred and codet_res.code:
                valid, passed, _ = await self._evaluate_code(codet_res.code, tests)
                if not valid or passed != len(tests):
                    return None
            if public_ok and codet_res.code and check_ast_compliance(codet_res.code) is None:
                if on("CODE_V2"):
                    from harness.code_codet import extract_func_signature
                    sig=extract_func_signature(raw_prompt)
                    if sig and checks.code_error(codet_res.code,raw_prompt,sig[0]):return None
                return Candidate(
                    answer=codet_res.code,
                    confidence=0.95 if codet_res.replaced_c0 else 0.85,
                    valid=True,
                    source=f"code_codet_{codet_res.source}",
                    completed_at=time.monotonic(),
                    meta=meta,
                )
            return None

        if best is not None and best.valid and best.meta.get("raw_ast_valid", True) and (
            not tests or best.meta.get("tests_passed", 0) == len(tests)
        ):
            return None

        prior_code = best.answer if best else ""
        prior_err = (best.meta.get("ast_error") if best else None) or "verification failed"
        repair_prompt = (
            pp.build_code_prompt(raw_prompt)
            + f"\n此前代码：\n{prior_code}\n错误：{prior_err}\n修复并只输出完整 Python 源码。\n{pp.ANSWER_TRIGGER}"
        )
        res = await session.call_generate(GenerationRequest(repair_prompt, max_tokens=384))
        if res is None:
            return None
        raw = res.text.rsplit("</think>", 1)[-1].strip("\r\n") if "</think>" in res.text else res.text.strip("\r\n")
        repaired, raw_ast_valid, submitted_ast_valid = pp.extract_code_submission_with_meta(raw, raw_prompt)
        if not raw_ast_valid:
            valid, passed, err = False, 0, "SyntaxError in repaired function body"
        else:
            valid, passed, err = await self._evaluate_code(repaired, tests)
            if valid and on("CODE_V2"):
                from harness.code_codet import extract_func_signature
                sig=extract_func_signature(raw_prompt)
                if sig and checks.code_error(repaired,raw_prompt,sig[0]):return None

        # STRICT PROTECTION: NEVER replace a valid Fast candidate with a broken repair or fewer passing tests.
        if best is not None and best.valid:
            if not valid:
                return None
            if passed < best.meta.get("tests_passed", 0):
                return None
        if not valid:
            return None
        conf = 0.94 if tests else 0.78
        return Candidate(
            answer=repaired,
            confidence=conf,
            valid=True,
            source="code_verify_repair",
            completed_at=time.monotonic(),
            meta={
                "ast_error": err,
                "tests_passed": passed,
                "tests_total": len(tests),
                "raw_ast_valid": raw_ast_valid,
                "submitted_ast_valid": submitted_ast_valid,
                "repair_triggered": True,
            },
        )


class CastSolver(BaseSolver):
    kind = "cast"

    def __init__(
        self,
        sandbox: Any = None,
        *,
        cast_temperature: float = 1.0,
        cast_ensemble: bool = False,
        cast_use_pick: bool = False,
    ) -> None:
        super().__init__(sandbox=sandbox)
        self.cast_temperature = float(cast_temperature)
        self.cast_ensemble = bool(cast_ensemble)
        self.cast_use_pick = bool(cast_use_pick)

    async def fast(self, session: QuestionSession) -> Candidate | None:
        from harness.cast_ensemble import DEFAULT_SHIFTS, combine_cast_orders

        started = time.monotonic()
        raw_prompt = session.state.get("prompt", "")
        image = session.state.get("image") or None
        names = pp.parse_cast_candidates(raw_prompt)
        multi = v9.trial("CAST_MULTI_CROP") and len(names) == 9
        cross = v9.trial("CAST_CROSS_ENS") and len(names) == 9
        shifts = DEFAULT_SHIFTS if self.cast_ensemble or multi or cross else (0,)
        blocked = frozenset(session.excluded_answers)
        observed=image
        detail=False
        if (not multi and self.cast_ensemble and image and os.getenv('V76_CAST_DETAIL')=='1' and
            session.state.get('phase') not in ('preview','buzz') and len(session.state.get('tiles')or())in (2,3)):
            gen=session.generation_id
            tiles=tuple(session.state.get('tiles')or())
            view=await review_view(session,'cast','primary_detail',started+.55)
            if not session.is_current(gen) or session.opponent_active or session.state.get('image')is not image or tuple(session.state.get('tiles')or())!=tiles:return None
            if view:observed=view[0];detail=True
        async def score(adapter):
            from serving.backend import expert_scope
            with expert_scope(adapter):
                return await score_cast_ensemble(
                    session.call_score, raw_prompt, observed, names=names, excluded=blocked,
                    temperature=self.cast_temperature, shifts=shifts,
                )

        if cross:
            primary, second = await asyncio.gather(score("cast-v8"), score("cast-b02"))
            res = v9.cast_mix(names, primary, second, blocked)
        else:
            res = await score(None)
        if res is None:
            return None
        if detail:note(session,'visual_result',task='cast',status='ok' if res.valid_orders==3 else 'incomplete',branch='primary')
        alt = {"decision": "off", "valid_orders": 0}
        if not cross and (multi or self.cast_ensemble and (on("CAST_STITCH_ORIG") or os.getenv("V7_CAST_ALT") == "1")) and blocked == session.excluded_answers:
            res, alt = await self._confirm(session, started, raw_prompt, image, names, res)
        if blocked != session.excluded_answers:
            # A changed legal set invalidates the optional decision's original shortlist.
            res = combine_cast_orders(names, res.per_shift_probs[:len(shifts)], session.excluded_answers)
            alt = dict(alt, decision="updated_exclusions")
            if res is None:
                return None
        source = "cast_ensemble_fast" if self.cast_ensemble else "cast_fast"
        candidate = self._candidate(names, res, source, alt)
        if not cross and not multi and v9.enabled("CAST_PAIRWISE") and image and blocked == session.excluded_answers:
            winner = await v9.pair(session, res, names)
            if winner and blocked == session.excluded_answers:
                from dataclasses import replace
                return replace(candidate, answer=winner, confidence=res.probs[winner],
                               meta={**candidate.meta, "pairwise": True, "agreement_3way": res.per_shift_top1[:3].count(winner)})
        return candidate

    async def _confirm(self, session, started, prompt, image, names, base):
        """Keep the first estimate unless all complementary orders and the joint mean agree."""
        from harness.cast_ensemble import combine_cast_orders

        state = session.state
        if state.get("phase") in ("preview", "buzz") or len(state.get("tiles") or ()) == 1:
            return base, {"decision": "preview", "valid_orders": 0}
        if base.valid_orders != 3:
            return base, {"decision": "partial", "valid_orders": 0}
        challenge=os.getenv('V76_CAST_CONFIRM')=='1' and len(state.get('tiles')or())in (2,3)
        multi = v9.trial("CAST_MULTI_CROP") and len(names) == 9
        protected = (not base.disagreement and not challenge) or base.probs[base.best_name] >= .60
        if (base.margin >= .40 if multi else protected):
            return base, {"decision": "protected", "valid_orders": 0}
        # Live refresh has an outer three-second timeout. Leave time for the base answer.
        now = time.monotonic()
        budget = min(0.75, 2.7 - (now - started), session.safe_remaining_ms() / 1000 - 0.20)
        if budget < 0.40 or session.opponent_active or session.is_purged:
            return base, {"decision": "budget", "valid_orders": 0}
        view=None
        if multi or (on("CAST_STITCH_ORIG") or os.getenv("V71_IMAGES")=="1" or challenge) and os.getenv("V76_CAST_DETAIL")!="1":
            gen=session.generation_id
            view=await review_view(session,"cast","complementary_orders",now+budget)
            budget=min(now+budget-time.monotonic(),session.safe_remaining_ms()/1000-.2)
            if not session.is_current(gen) or session.opponent_active or budget<.20:
                return base, {"decision":"budget","valid_orders":0}
            if view:image=view[0]
            elif multi or on("CAST_STITCH_ORIG"):return base,{"decision":"missing_stitch","valid_orders":0}
        try:
            extra = await asyncio.wait_for(score_cast_ensemble(
                session.call_score, prompt, image, names=names, excluded=session.excluded_answers,
                temperature=self.cast_temperature, reverse_orders=not multi and not on('CAST_STITCH_ORIG'),
            ), timeout=budget)
        except asyncio.TimeoutError:
            return base, {"decision": "timeout", "valid_orders": 0, "elapsed_ms": round(1000 * (time.monotonic() - now))}
        if view:
            note(session,"visual_result",task="cast",status="ok" if extra and extra.valid_orders==3 else "incomplete")
        info = {"decision": "incomplete", "valid_orders": extra.valid_orders if extra else 0,
                "base_confidence": base.probs[base.best_name], "base_margin": base.margin,
                "elapsed_ms": round(1000 * (time.monotonic() - now))}
        if not extra or extra.valid_orders != 3:
            return base, info
        if multi:
            from harness.cast_ensemble import fuse_visible
            if not session.is_current(gen) or session.opponent_active:
                return base, dict(info, decision="stale")
            return fuse_visible(names, base, extra, session.excluded_answers), dict(info, decision="soft_zoom")
        if os.getenv("V8_CAST_STITCH_MEAN") == "1" and view and base.disagreement:
            mean = combine_cast_orders(
                names, base.per_shift_probs + extra.per_shift_probs, session.excluded_answers
            )
            if mean:
                return mean, dict(info, decision="stitch_mean")
        challenger = extra.best_name
        pool = set(sorted(names, key=base.probs.get, reverse=True)[:2]) | set(base.per_shift_top1)
        clear = all(row[challenger] > max(row[n] for n in names if n != challenger)
                    for row in extra.per_shift_probs)
        if not clear or challenger not in pool:
            return base, dict(info, decision="unconfirmed")
        if challenger == base.best_name:
            return base, dict(info, decision="confirmed")
        joint = combine_cast_orders(names, base.per_shift_probs + extra.per_shift_probs, session.excluded_answers)
        if joint is None or joint.best_name != challenger or joint.margin <= 0:
            return base, dict(info, decision="no_joint_support")
        return joint, dict(info, decision="switched", original_rank=sorted(
            names, key=base.probs.get, reverse=True).index(challenger) + 1)

    def _candidate(self, names, res, source, alt):
        # Three-way diagnostics always refer to the original orders, even after confirmation.
        expected = 3 if self.cast_ensemble else 1
        votes = res.per_shift_top1[:expected]
        return Candidate(
            answer=res.best_name,
            confidence=res.probs[res.best_name],
            valid=True,
            source=source,
            completed_at=time.monotonic(),
            meta={
                "label_scores": dict(res.probs), "candidates": names,
                "agreement_3way": votes.count(res.best_name),
                "valid_orders": len(votes), "missing_orders": expected - len(votes),
                "disagreement": len(set(votes)) > 1,
                "top2_stable": res.top2_stable, "jsd": res.jsd, "margin": res.margin,
                "per_shift_top1": list(votes), "per_shift_probs": res.per_shift_probs[:expected],
                "alt_shift_probs": res.per_shift_probs[expected:],
                "cast_alt": alt, "verify_decision": alt["decision"],
            },
        )

    async def choose_tile_async(self, session: QuestionSession, state: dict[str, Any]) -> int:
        if not self.cast_use_pick:
            return self.choose_tile(state)
        raw_prompt = state.get("prompt", "")
        image = state.get("image") or None
        revealed = state.get("tiles") or ()
        tile, _meta = await choose_tile_with_pick(session.call_score, raw_prompt, image, revealed)
        return tile

    def rerank_with_exclusions(self, session: QuestionSession) -> list[Candidate] | None:
        from harness.cast_ensemble import combine_cast_orders

        for cand in reversed(session.candidates):
            scores = cand.meta.get("label_scores")
            names = cand.meta.get("candidates")
            if isinstance(scores, dict) and isinstance(names, list):
                orders = cand.meta.get("per_shift_probs") or (scores,)
                alt = cand.meta.get("cast_alt", {"decision": "off", "valid_orders": 0})
                if any(session.is_excluded(n) and scores.get(n, 0) > 0 for n in names):
                    alt = dict(alt, decision="updated_exclusions")
                else:
                    orders = (*orders, *cand.meta.get("alt_shift_probs", ()))
                res = combine_cast_orders(names, orders, session.excluded_answers)
                if res is None:
                    return []
                return [self._candidate(names, res, "cast_verify_excluded_rerank", alt)]
        return None

    async def verify(self, session: QuestionSession) -> Candidate | None:
        reranked = self.rerank_with_exclusions(session)
        if reranked:
            return reranked[0]
        return None

    @staticmethod
    def choose_tile(state: dict[str, Any]) -> int:
        """Select an unrevealed tile (1..9), prioritizing center then edges then corners."""
        revealed = set(state.get("tiles") or ())
        for tile in (5, 2, 4, 6, 8, 1, 3, 7, 9):
            if tile not in revealed:
                return tile
        raise ValueError("All 9 cast tiles are already revealed")


class ObjectSolver(BaseSolver):
    kind = "object"

    def __init__(self, sandbox: Any = None, *, object_policy: str = "entropy_first") -> None:
        super().__init__(sandbox=sandbox)
        self.object_policy_mode = object_policy
        self._policy = ObjectPolicy(mode=object_policy)

    async def fast(self, session: QuestionSession) -> Candidate | None:
        # Strict Zero-RAG: use ONLY public prompt and paired public events history.
        async def _gen_one(
            prompt: str,
            max_tokens: int,
            temperature: float = 0.0,
            *,
            regex: str | None = None,
        ) -> str | None:
            req = _make_generation_request(prompt, max_tokens=max_tokens, temperature=temperature, regex=regex)
            res = await session.call_generate(req)
            return res.text if res is not None else None

        async def _gen_many(
            specs: list[tuple[str, int, float] | tuple[str, int, float, str | None]],
        ) -> list[str | None]:
            reqs = [
                _make_generation_request(
                    s[0],
                    max_tokens=s[1],
                    temperature=s[2],
                    regex=s[3] if len(s) >= 4 else None,
                )
                for s in specs
            ]
            results = await session.call_generate_many(reqs)
            return [r.text if r is not None else None for r in results]

        _gen_many.accepts_regex = True  # type: ignore[attr-defined]

        explicit_mode = session.state.get("object_mode")
        if explicit_mode in ("ask", "guess"):
            context = _format_object_public_history(session.state)
            turn = int(session.state.get("turn") or (len(pair_pk_object_events(session.state)) + 1))
            excluded_norm = {s.strip().casefold() for s in session.excluded_answers}
            decision = await self._policy._direct_action(
                context,
                explicit_mode,
                excluded_norm,
                turn,
                _gen_one,
            )
            if on("OBJECT_COMP") and decision.action=="ask":
                from harness.object_policy import safe_question,binary_question,_norm_text
                if not binary_question(decision.text):
                    asked={_norm_text(t["text"]) for t in pair_pk_object_events(session.state)}
                    return Candidate(safe_question(asked),.5,True,"object_ask",time.monotonic(),{"mode":"ask"})
            return Candidate(
                answer=decision.text,
                confidence=decision.confidence,
                valid=bool(decision.text),
                source=f"object_{decision.action}_{decision.mode}",
                completed_at=time.monotonic(),
                meta={
                    "mode": decision.action,
                    "policy": decision.mode,
                    "candidates": list(decision.candidates),
                    "top_question_score": decision.top_question_score,
                    "diagnostics": decision.diagnostics,
                },
            )

        safe_ms = session.safe_remaining_ms()
        deadline = None if math.isinf(safe_ms) else time.monotonic() + max(0.05, safe_ms / 1000.0)
        decision = await self._policy.decide(
            session.state,
            _gen_one,
            _gen_many,
            deadline=deadline,score_fn=getattr(session,"call_score",None),
        )
        return Candidate(
            answer=decision.text,
            confidence=decision.confidence,
            valid=bool(decision.text),
            source=f"object_{decision.action}_{decision.mode}",
            completed_at=time.monotonic(),
            meta={
                "mode": decision.action,
                "policy": decision.mode,
                "candidates": list(decision.candidates),
                "top_question_score": decision.top_question_score,
                "diagnostics": decision.diagnostics,
            },
        )

    async def verify(self, session: QuestionSession) -> Candidate | None:
        # Re-check public history and excluded guesses with Zero-RAG.
        ranked = session.ranked_candidates()
        if ranked and ranked[0].valid:
            return None
        return await self.fast(session)


def build_solver_registry(
    sandbox: Any = None,
    *,
    arc_program_search_fn: Callable[..., Awaitable[Candidate | None]] | None = None,
    arc_d4_vote_fn: Callable[..., Awaitable[Candidate | None]] | None = None,
    enable_arc_search: bool = True,
    arc_search_budget_s: float = 4.0,
    cast_temperature: float = 1.0,
    cast_ensemble: bool = False,
    cast_use_pick: bool = False,
    code_codet: bool = False,
    math_multi_calc: bool = False,
    math_help_fusion: bool = True,
    arc_cpu_solver: bool = True,
    arc_feedback_repair: bool = False,
    object_policy: str = "entropy_first",
) -> dict[str, BaseSolver]:
    if enable_arc_search and (arc_program_search_fn is None or arc_d4_vote_fn is None):
        from harness.arc_search import ArcProgramSearch

        engine = ArcProgramSearch(
            enable_cpu_solver=arc_cpu_solver,
            enable_feedback_repair=arc_feedback_repair,
        )
        if arc_program_search_fn is None:
            arc_program_search_fn = engine.search_programs
        if arc_d4_vote_fn is None:
            arc_d4_vote_fn = engine.vote_d4
    return {
        "arc": ArcSolver(
            sandbox=sandbox,
            program_search_fn=arc_program_search_fn,
            d4_vote_fn=arc_d4_vote_fn,
            search_budget_s=arc_search_budget_s,
        ),
        "picture": PictureSolver(sandbox=sandbox),
        "poem": PoemSolver(sandbox=sandbox),
        "riddle": RiddleSolver(sandbox=sandbox),
        "math": MathSolver(
            sandbox=sandbox,
            math_multi_calc=math_multi_calc,
            math_help_fusion=math_help_fusion,
        ),
        "code": CodeSolver(sandbox=sandbox, code_codet=code_codet),
        "cast": CastSolver(
            sandbox=sandbox,
            cast_temperature=cast_temperature,
            cast_ensemble=cast_ensemble,
            cast_use_pick=cast_use_pick,
        ),
        "object": ObjectSolver(sandbox=sandbox, object_policy=object_policy),
    }


def get_solver(kind: str, sandbox: Any = None, **kwargs: Any) -> BaseSolver:
    if kind not in pp.VALID_KINDS:
        raise ValueError(f"Unsupported task kind: {kind!r}")
    return build_solver_registry(sandbox=sandbox, **kwargs)[kind]


def create_session_for_question(
    state: dict[str, Any],
    backend: Any,
    *,
    sandbox: Any = None,
    submit_margin_ms: float = 300.0,
    solvers: dict[str, BaseSolver] | None = None,
    **session_kwargs: Any,
) -> QuestionSession:
    """Protocol-compatible adapter accepting a pk_agent.py state dict directly."""
    kind = state["kind"]
    qid = str(state.get("number", state.get("id", "unknown")))
    registry = solvers if solvers is not None else build_solver_registry(sandbox=sandbox)
    if kind not in registry:
        raise ValueError(f"Unsupported task kind: {kind!r}")
    return QuestionSession(
        question_id=qid,
        kind=kind,
        backend=backend,
        solver=registry[kind],
        state=state,
        deadline_s=state.get("remaining"),
        submit_margin_ms=submit_margin_ms,
        **session_kwargs,
    )
