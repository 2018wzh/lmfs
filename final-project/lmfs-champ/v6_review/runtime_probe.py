"""Deterministic, local probes of frozen B4E2. No model / task bank / network requests."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import sys

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent / "v5/evidence/candidate_v5_B4E2"
sys.path.insert(0, str(RUNTIME))
from harness import pk_server, math_fusion
from harness.sandbox import SandboxPool

assert Path(pk_server.__file__).resolve().is_relative_to(RUNTIME)


class Backend:
    def __init__(self, kind):
        self.kind = kind
        self.prompts = []

    async def generate(self, request):
        self.prompts.append(request.prompt)
        if self.kind == "picture":
            return SimpleNamespace(text="青松" if "青" in request.prompt else "红花")
        return SimpleNamespace(text="石" if "清泉白" in request.prompt else "雨雪霜风")


class Socket:
    def __init__(self):
        self.data = []

    async def send(self, data):
        self.data.append(json.loads(data))


async def hint_probe(kind, preview):
    hint = "首字为青" if kind == "picture" else "春山如画，清泉白_。"
    b = Backend(kind)
    m = pk_server.MatchSessionHandler(b, help_if_free=True, smart_help=True)
    plain = dict(
        number=1,
        kind=kind,
        team="B",
        remaining=5,
        events=[],
        image="mock" if kind == "picture" else "",
        prompt="请根据图回答两个字。" if kind == "picture" else "春山如画，____。",
    )
    ws = Socket()
    if preview:
        m.latest = dict(plain, phase="preview", rev=1)
        await m._decide_and_send(ws, m.latest)
        await m.session._await_fast_if_needed()
        await asyncio.sleep(0)
    before = len(b.prompts)
    m.latest = dict(
        plain,
        phase="answer",
        rev=2,
        remaining=10,
        active="B",
        inherited="B",
        hint=hint,
        events=[dict(action="help", team="A", value=hint)],
    )
    await m._decide_and_send(ws, m.latest)
    assert ws.data[-1]["action"] == "answer"
    result = dict(
        kind=kind,
        preview=preview,
        calls_after_hint=len(b.prompts) - before,
        hint_in_request=any(("青" if kind == "picture" else "清泉白") in p for p in b.prompts),
        answer=ws.data[-1]["value"],
        respects_hint=("青" if kind == "picture" else "清泉白") in ws.data[-1]["value"],
    )
    await m._close_current_session()
    return result


async def consensus_probe():
    # Three copies differ only in local variable names. One distinct solution and Fast agree.
    async def generate(specs):
        assert len(specs) == 4
        return [f"{var}=2\nresult={var}+1" for var in "abc"] + ["result=2+2"]

    with SandboxPool(1) as sb:

        async def run(code, timeout_s):
            res = sb.eval_math_calc(code, timeout_s)
            assert res["status"] == "done"
            return dict(value=res["result"])

        res = await math_fusion.run_math_multi_calc("Compute 2+2.", None, "4", True, generate, run)
    return {k: res[k] for k in ("source", "chosen", "confidence", "clusters")}


class MathBackend:
    def __init__(self, wrong):
        self.wrong = wrong
        self.batches = []
        self.fast_calls = 0

    async def generate(self, req):
        self.fast_calls += 1
        return SimpleNamespace(text="4")

    async def generate_many(self, reqs, **kwargs):
        self.batches.append([(r.prompt, r.max_tokens, r.temperature) for r in reqs])
        increment = 1 if self.wrong else 2
        return [
            SimpleNamespace(text=code)
            for code in [f"{var}=2\nresult={var}+{increment}" for var in "abc"] + ["result=2+2"]
        ]


async def verify_probe(wrong, used):
    # Real math solver, execution pool, task registry and decisions. Only generation/transport are stubs.
    backend = MathBackend(wrong)
    with SandboxPool(1) as sb:
        handler = pk_server.MatchSessionHandler(
            backend, sandbox=sb, math_multi_calc=True, help_if_free=True, smart_help=True
        )
        ws = Socket()
        for rev, phase in enumerate(["preview", "buzz", "answer"], 1):
            snap = dict(
                number=1,
                kind="math",
                team="A",
                active="A",
                prompt="Compute 2+2.",
                rev=rev,
                phase=phase,
                remaining=10 if rev == 3 else 5,
                events=[],
                image="",
                used={"A": used},
            )
            handler.latest = snap
            await handler._decide_and_send(ws, snap)
            while handler.session._tasks:
                await asyncio.sleep(0.001)
            if rev == 1:
                first = len(backend.batches)
        candid = [(c.answer, c.source, c.confidence) for c in handler.session.candidates]
        await handler._close_current_session()
    return dict(
        wrong_copies=wrong,
        used=used,
        preview_batches=first,
        fast_calls=backend.fast_calls,
        calc_batches=[len(batch) for batch in backend.batches],
        distinct_request_sets=len({tuple(b) for b in backend.batches}),
        candidates=candid,
        actions=ws.data,
    )


async def main():
    report = dict(
        synthetic_only=True,
        hints=[await hint_probe(k, p) for k in ["picture", "poem"] for p in [True, False]],
        calc=await consensus_probe(),
        unchanged=[
            await asyncio.wait_for(verify_probe(w, u), 10) for w, u in [(False, 0), (True, 0), (True, 2)]
        ],
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    (HERE / "runtime_probe.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8"
    )


if __name__ == "__main__":
    asyncio.run(main())
