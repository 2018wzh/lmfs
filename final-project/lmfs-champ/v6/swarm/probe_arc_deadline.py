"""Exercise the ARC verification cap with a synthetic prompt and a local stub."""
import asyncio
import json
import time
from types import SimpleNamespace

from harness.session import QuestionSession
from harness.solvers import build_solver_registry


CAP_S = 0.35
SESSION_S = 5.0
PROMPT = (
    "--Example 0--\nINPUT:\n[[1,0],[1,0]]\nOUTPUT:\n[[1,0],[1,0]]\n"
    "--Test Input--\n[[1,0],[1,0]]"
)


class Stub:
    def __init__(self):
        self.programs = []
        self.d4 = []
        self.cancelled = []
        self.blocked_id = None

    async def generate(self, request):
        if request.regex is None:
            self.programs.append((request.prompt, request.max_tokens, request.temperature))
            return SimpleNamespace(text="")
        self.d4.append(time.monotonic())
        if len(self.d4) == 4:
            self.blocked_id = request.request_id
            # Let the real asyncio deadline cancel this request during stage two.
            await asyncio.Event().wait()
        if self.cancelled:
            await asyncio.sleep(0.02)
        return SimpleNamespace(text="10\n10")

    async def cancel(self, request_id):
        assert request_id == self.blocked_id
        self.cancelled.append(time.monotonic())


async def main():
    backend = Stub()
    # Bypass CPU rules so that the dummy task reaches D4. Empty programs never run.
    solver = build_solver_registry(
        sandbox=SimpleNamespace(), arc_cpu_solver=False, arc_search_budget_s=CAP_S
    )["arc"]
    session = QuestionSession(
        "synthetic", "arc", backend, solver=solver, state={"prompt": PROMPT},
        deadline_s=SESSION_S, submit_margin_ms=0,
    )
    start = time.monotonic()
    candidate = await session._run_verify(session.generation_id)
    elapsed = time.monotonic() - start
    assert len(backend.cancelled) == 1
    cancelled = backend.cancelled[0]
    after_cancel = sum(t >= cancelled for t in backend.d4)
    after_cap = sum(t >= start + CAP_S for t in backend.d4)
    assert len(backend.programs) == 4 and backend.programs[0] == backend.programs[3]
    assert len(backend.d4) == 8 and after_cancel == after_cap == 4
    assert candidate is not None and candidate.meta["valid_votes"] == 7
    assert CAP_S < elapsed < SESSION_S
    print(json.dumps({
        "cap_ms": int(1000 * CAP_S),
        "session_ms": int(1000 * SESSION_S),
        "cancel_ms": round(1000 * (cancelled - start), 1),
        "elapsed_ms": round(1000 * elapsed, 1),
        "program_calls": len(backend.programs),
        "unique_program_requests": len(set(backend.programs)),
        "d4_calls": len(backend.d4),
        "cancellations": len(backend.cancelled),
        "d4_calls_after_cancel": after_cancel,
        "d4_calls_after_cap": after_cap,
        "valid_votes": candidate.meta["valid_votes"],
    }, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
