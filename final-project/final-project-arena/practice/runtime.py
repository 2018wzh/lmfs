"""Offline exercise set for the local practice judge."""
import json
import random
from pathlib import Path


def default_key():
    return ""


def bank_name():
    return "dev"


def draw(seed, bank):
    if bank != bank_name():
        raise ValueError("只支持开发题")
    cards = json.loads((Path(__file__).resolve().parents[1] / "dev_questions/cards.json").read_text("utf8"))
    rng = random.Random(seed)
    # Preserve the two poem directions. Shuffle only within a category.
    for start, stop in [(0,2),(2,4),(6,8),(12,14),(14,16),(16,18)]:
        cards[start:stop] = rng.sample(cards[start:stop], stop-start)
    cards[8:12] = rng.sample([rng.choice(cards[8:10]),rng.choice(cards[10:12])],2)
    return cards


def public():
    import os
    return os.getenv("LMFS_PUBLIC_PRACTICE")=="1"
