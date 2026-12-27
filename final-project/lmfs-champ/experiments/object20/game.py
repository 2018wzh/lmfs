"""Public-only 20Q state machine, matching practice/pk.py adjudication."""
from dataclasses import dataclass
from typing import Literal

ActionKind = Literal["ask", "answer", "timeout"]
VerdictKind = Literal["yes", "no", "inappropriate", "correct", "wrong"]


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    text: str = ""


@dataclass(frozen=True)
class Verdict:
    kind: VerdictKind
    invalid_reason: str | None = None


@dataclass(frozen=True)
class Turn:
    team: str
    turn: int
    action: Action
    verdict: VerdictKind


@dataclass(frozen=True)
class PublicState:
    active: str
    turn: int
    scores: tuple[int, int]
    history: tuple[Turn, ...]
    finished: bool
    unresolved: bool
    ask_cost: int = 0
    prompt: str = ""

    @property
    def remaining(self) -> int:
        return 0 if self.finished else 21 - self.turn


class Game:
    def __init__(self, first: str = "A", prompt: str = ""):
        if first not in ("A", "B"):
            raise ValueError("Invalid starting team")
        self.prompt = prompt
        self._state = PublicState(first, 1, (0, 0), (), False, False, prompt=self.prompt)

    @property
    def state(self) -> PublicState:
        return self._state

    def step(self, action: Action, verdict: Verdict) -> PublicState:
        state = self._state
        if state.finished:
            raise ValueError("Terminal game")
        if verdict.invalid_reason:
            raise ValueError("Invalid adjudication")
        if action.kind not in ("ask", "answer", "timeout"):
            raise ValueError("Invalid action")
        if verdict.kind not in ("yes", "no", "inappropriate", "correct", "wrong"):
            raise ValueError("Invalid verdict")
        if action.kind == "timeout":
            if verdict.kind != "wrong":
                raise ValueError("Timeout must be wrong")
            public_action = Action("timeout")
        else:
            if not action.text.strip() or len(action.text) > 32000:
                raise ValueError("Invalid action text")
            corrected = "ask" if verdict.kind in ("yes", "no", "inappropriate") else "answer"
            public_action = Action(corrected, action.text)
        history = state.history + (Turn(state.active, state.turn, public_action, verdict.kind),)
        scores = list(state.scores)
        correct = verdict.kind == "correct"
        unresolved = not correct and state.turn == 20
        finished = correct or unresolved
        if correct:
            scores[0 if state.active == "A" else 1] += 25
        elif unresolved:
            scores = [score - 5 for score in scores]
        active = state.active if finished else ("B" if state.active == "A" else "A")
        self._state = PublicState(active, state.turn if finished else state.turn + 1,
                                  tuple(scores), history, finished, unresolved, prompt=self.prompt)
        return self._state
