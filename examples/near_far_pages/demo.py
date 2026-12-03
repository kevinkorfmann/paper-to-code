"""One-head illustration of separate regional page ranking."""

import json
import math


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def page_score(query, keys, mode):
    if mode == "mean":
        summary = [sum(col) / len(col) for col in zip(*keys, strict=True)]
    elif mode == "minmax":
        summary = [(max(col) if q >= 0 else min(col))
                   for q, col in zip(query, zip(*keys, strict=True), strict=True)]
    else:
        raise ValueError(f"Unknown scoring mode: {mode}")
    return dot(query, summary)


def select(query, regions, modes, page_budgets, protected, total):
    """Regions map to (page name, {token ID: key}) pairs."""
    if total < len(protected):
        raise ValueError("The token budget must cover all protected tokens.")
    pages, candidates = {}, {}
    for region, entries in regions.items():
        ranked = sorted(entries, key=lambda p: (
            -page_score(query, list(p[1].values()), modes[region]), p[0]))
        winners = ranked[:page_budgets[region]]
        pages[region] = [name for name, _ in winners]
        for _, tokens in winners:
            candidates.update({i: key for i, key in tokens.items() if i not in protected})
    ranked_tokens = sorted(candidates, key=lambda i: (-dot(query, candidates[i]), i))
    return pages, sorted(protected) + ranked_tokens[:total - len(protected)]


QUERY = (1, 1)
REGIONS = {
    "near": [("steady", {5: (3, 3), 6: (3, 3)}),
             ("loose", {7: (8, -5), 8: (-5, 8)})],
    "far": [("spike", {1: (10, 0), 2: (-8, 0)}),
            ("moderate", {3: (2, 2), 4: (2, 2)})],
}
PROTECTED = {0: (0, 0)}


def run():
    all_keys = PROTECTED | {i: k for entries in REGIONS.values()
                            for _, keys in entries for i, k in keys.items()}
    logits = {i: dot(QUERY, k) for i, k in all_keys.items()}
    weights = {i: math.exp((v - max(logits.values())) / math.sqrt(2))
               for i, v in logits.items()}
    output = {}
    for label, near, far in [("regional", "mean", "minmax"),
                             ("all_mean", "mean", "mean"),
                             ("all_minmax", "minmax", "minmax")]:
        pages, tokens = select(QUERY, REGIONS, {"near": near, "far": far},
                               {"near": 1, "far": 1}, PROTECTED, 3)
        output[label] = {
            "pages": pages, "tokens": tokens,
            "original_dense_mass": round(sum(weights[i] for i in tokens)
                                         / sum(weights.values()), 6),
        }
    return output


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
