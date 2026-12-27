"""CPU-only ARC estimates. No model-backed probabilities are inferred here."""
from pathlib import Path
from functools import lru_cache
import json
import math


@lru_cache(maxsize=1)
def weights():
    return json.loads(Path(__file__).with_name("calib_weights.json").read_text())


def estimate(length, solved=None, params=None):
    w = weights() if params is None else params
    x = [min(length / 1500, 3), int(bool(solved))]
    model = w["prior"] if solved is None else w["model"]
    if isinstance(model, dict):
        z = model["intercept"] + sum(a*b for a,b in zip(x, model["coef"]))
    else:
        z = 0.0
        for node in model:
            while isinstance(node, list):
                node = node[2 if x[node[0]] <= node[1] else 3]
            z += node
    return 1 / (1 + math.exp(-z))
