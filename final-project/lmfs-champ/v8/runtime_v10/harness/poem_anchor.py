"""Parametric verse recall. No poem text, metadata or retrieval index at runtime."""

from contracts import prompt_protocol as pp
import re


def recall_prompt(fragment):
    return "[POEM]\n《诗经》请背诵包含“" + fragment + "”的原诗。从篇首连写全篇汉字，不要篇名和标点。"


def _mask(prompt):
    body = "".join(pp.extract_poem_skeleton(prompt).body_lines)
    return "".join(c for c in body if c in pp.UNDERSCORE_CHARS or pp.strip_non_cjk(c))


def hints(prompt):
    spans = [s for s in re.split("[＿_]+", _mask(prompt)) if len(s) >= 4]
    cues = []
    if spans:
        for s in (spans[0][:8], spans[-1][-8:], max(spans, key=len)[:12], spans[-1][-4:]):
            if s not in cues:
                cues.append(s)
    return cues


def interior_hint(prompt, used):
    """Select one contiguous interior cue, never spanning a hidden character."""
    windows = (
        span[i : i + 8] for span in re.split("[＿_]+", _mask(prompt)) for i in range(1, len(span) - 8)
    )
    return max((s for s in windows if s not in used), key=lambda s: len(set(s)), default=None)


def matching_fills(prompt, recalled):
    """Return distinct fills, each agreeing with every revealed character."""
    mask = _mask(prompt)
    known = [(i, c) for i, c in enumerate(mask) if c not in pp.UNDERSCORE_CHARS]
    if len(known) < 4 or len(known) == len(mask):
        return set()
    seq = pp.strip_non_cjk(recalled)
    matches = set()
    for j in range(len(seq) - len(mask) + 1):
        if all(seq[j + i] == c for i, c in known):
            matches.add("".join(seq[j + i] for i, c in enumerate(mask) if c in pp.UNDERSCORE_CHARS))
    return matches


def align(prompt, recalled):
    matches = matching_fills(prompt, recalled)
    return matches.pop() if len(matches) == 1 else None


def fit_missing(prompt, chars, expected):
    """An overlong reply must carry the complete visible context. Never crop it."""
    if len(chars) == expected:
        return chars
    return align(prompt, chars) if len(chars) > expected else None
