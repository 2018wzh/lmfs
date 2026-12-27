import re
from typing import Any, Sequence

_VERDICT_ACTIONS = frozenset({"yes", "no", "inappropriate", "correct", "wrong", "timeout"})
_PLAY_ACTIONS = frozenset({"ask", "answer"})


def pair_pk_object_events(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Pair official pk.py dual events into chronological turns.

    Handles:
      - Dual events: {"action": "ask"|"answer", "value": ...} followed by
        {"action": "yes"|"no"|"inappropriate"|"correct"|"wrong"|"timeout"}
        sharing (number, turn, team) (or adjacent with rev progression).
      - Standalone timeout events.
      - Single-event legacy dicts carrying "reply" or "result".
    """
    raw_events = state.get("events") or state.get("history") or []
    paired: list[dict[str, Any]] = []
    pending: dict[tuple[Any, Any, Any], dict[str, Any]] = {}

    for idx, ev in enumerate(raw_events):
        if not isinstance(ev, dict):
            continue
        number = ev.get("number", state.get("number"))
        turn = ev.get("turn", idx + 1)
        team = ev.get("team", ev.get("actor"))
        action = str(ev.get("action") or "").strip().lower()
        rev = ev.get("rev", idx)
        text = str(ev.get("value") if ev.get("value") is not None else ev.get("text") or "").strip()
        explicit_verdict = ev.get("reply") if ev.get("reply") is not None else ev.get("result")
        if explicit_verdict is None and "verdict" in ev:
            explicit_verdict = ev.get("verdict")

        key = (number, turn, team)

        # Single-event backward-compatible record already carrying verdict/reply/result.
        if action in _PLAY_ACTIONS and explicit_verdict is not None:
            paired.append(
                {
                    "turn": turn,
                    "team": team,
                    "action": action,
                    "text": text,
                    "verdict": str(explicit_verdict).strip().lower(),
                    "rev": rev,
                }
            )
            continue

        if action in _PLAY_ACTIONS:
            entry = {
                "turn": turn,
                "team": team,
                "action": action,
                "text": text,
                "verdict": "",
                "rev": rev,
            }
            pending[key] = entry
            paired.append(entry)
            continue

        if action in _VERDICT_ACTIONS:
            matched = pending.pop(key, None)
            if matched is None:
                # Try matching latest unanswered play event for the same (number, team).
                for pkey in list(pending.keys())[::-1]:
                    if pkey[0] == number and pkey[2] == team:
                        matched = pending.pop(pkey)
                        break
            if matched is not None:
                matched["verdict"] = action
                if rev is not None:
                    matched["rev"] = rev
            elif action == "timeout":
                paired.append(
                    {
                        "turn": turn,
                        "team": team,
                        "action": "timeout",
                        "text": text,
                        "verdict": "timeout",
                        "rev": rev,
                    }
                )
            continue

        if action == "timeout":
            paired.append(
                {
                    "turn": turn,
                    "team": team,
                    "action": "timeout",
                    "text": text,
                    "verdict": str(explicit_verdict or "timeout").strip().lower(),
                    "rev": rev,
                }
            )

    paired.sort(
        key=lambda item: (
            item["turn"] if item["turn"] is not None else -1,
            item["rev"] if item["rev"] is not None else -1,
        )
    )
    return paired


def object_state_version(state: dict[str, Any]) -> tuple[Any, ...]:
    """Deterministic version tuple for caching / state-change detection."""
    turns = pair_pk_object_events(state)
    active = state.get("active") if "active" in state else state.get("team")
    return (
        state.get("number"),
        state.get("turn"),
        active,
        tuple((t["turn"], t["team"], t["action"], t["text"], t["verdict"]) for t in turns),
    )


def format_object_public_context(
    public_prompt: str,
    turns: Sequence[dict[str, Any]],
    active_team: str | None = None,
    remaining: int | None = None,
) -> str:
    """Format strictly public prompt + paired history for the model."""
    parts: list[str] = []
    if public_prompt and public_prompt.strip():
        parts.append(public_prompt.strip())
    if remaining is not None:
        parts.append(f"当前剩余回合：{remaining}。")

    history_lines: list[str] = []
    for t in turns:
        action = t.get("action")
        text = t.get("text", "")
        verdict = t.get("verdict") or "pending"
        if action in ("ask", "answer") and text:
            if active_team is not None:
                actor = "我方" if t.get("team") == active_team else "对方"
            else:
                actor = str(t.get("team") or "玩家")
            history_lines.append(f"{actor} {action}: {text} -> {verdict}")
        elif action == "timeout":
            actor = "我方" if active_team is not None and t.get("team") == active_team else "对方"
            history_lines.append(f"{actor} timeout -> timeout")

    if history_lines:
        parts.append("公开问答历史：\n" + "\n".join(history_lines))
    return "\n\n".join(parts)


def clean_object_output(text: str | None, mode: str) -> str:
    """Normalize raw model output for ask / guess actions."""
    s = (text or "").strip()
    if not s:
        return ""
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if not lines:
        return ""
    line = lines[0]
    line = re.sub(r"^(?:答案|回答|问题|猜测|提问)[:：]\s*", "", line).strip()
    line = re.sub(r"^\s*\d+[.、)）]\s*", "", line).strip()
    if mode in ("guess", "answer"):
        line = re.split(r"[、,，;；/]", line)[0].strip()
        line = line.strip("「」『』“”\"'。！!？?`")
    else:
        line = line.strip("「」『』“”\"'`")
        if line and not line.endswith(("？", "?")):
            line += "？"
    return line.strip()
