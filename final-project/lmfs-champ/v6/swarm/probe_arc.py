"""Reproduce ARC example-order sensitivity on synthetic same-size grids only."""
import json
import random
from collections import Counter

from harness import arc_more


SEED = 817
TRIALS = 100


def sample(rng, colors):
    while True:
        grid = [[rng.randrange(colors) for _ in range(5)] for _ in range(3)]
        if len(set(arc_more.flatten(grid))) == colors:
            return grid


def transform(grid):
    return [[7 if c == 2 else c for c in row[1:] + row[:1]] for row in grid]


def consistent_mapping(pairs, test):
    """Control for arc_more.second on this same-size subset, preserving identity pairs."""
    prior = arc_more.simple(pairs, test, budget_ms=180)
    if prior is not None:
        return prior
    tables = {}
    for i, (grid, target) in enumerate(pairs):
        valid = {}
        for key, candidate in arc_more.emit(arc_more.frozen(grid), "same"):
            if (i and key not in tables) or arc_more.shape(candidate) != arc_more.shape(target):
                continue
            table = tables.get(key, {}).copy()
            for src, dst in zip(arc_more.flatten(candidate), arc_more.flatten(target)):
                if table.setdefault(src, dst) != dst:
                    break
            else:
                valid[key] = table
        tables = valid
        if not tables:
            return None

    outputs = [set(), set()]
    for key, candidate in arc_more.emit(arc_more.frozen(test), "same"):
        if key not in tables:
            continue
        table = tables[key]
        if all(src == dst for src, dst in table.items()):
            outputs[0].add(candidate)
        elif len(table) > 1 and all(c in table for c in arc_more.flatten(candidate)):
            outputs[1].add(tuple(tuple(table[c] for c in row) for row in candidate))
    best = outputs[0] or outputs[1]
    if len(best) != 1:
        return None
    return {"output": [list(row) for row in next(iter(best))]}


def main():
    rng = random.Random(SEED)
    solvers = {"runtime": arc_more.solve_arc_cpu, "consistent_mapping": consistent_mapping}
    summary = {name: Counter() for name in solvers}
    for _ in range(TRIALS):
        a, b, test = sample(rng, 2), sample(rng, 3), sample(rng, 3)
        pairs = [(a, transform(a)), (b, transform(b))]
        noise = [(a, sample(rng, 3)), (b, sample(rng, 3))]
        for name, solve in solvers.items():
            for order, demos in (("identity_first", pairs), ("remap_first", pairs[::-1])):
                result = solve(demos, test)
                if result is None:
                    summary[name][order + "_abstained"] += 1
                else:
                    assert result["output"] == transform(test)
                    summary[name][order + "_correct"] += 1
            assert solve(noise, test) is None
            summary[name]["negative_abstained"] += 1

    assert summary["runtime"]["identity_first_abstained"] == TRIALS
    assert summary["runtime"]["remap_first_correct"] == TRIALS
    for order in ("identity_first", "remap_first"):
        assert summary["consistent_mapping"][order + "_correct"] == TRIALS
    print(json.dumps({"seed": SEED, "trials": TRIALS, **summary}, sort_keys=True))


if __name__ == "__main__":
    main()
