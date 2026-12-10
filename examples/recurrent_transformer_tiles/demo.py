"""Scalar Recurrent Transformer, comparing naive and dyadic prefix schedules."""
from dataclasses import dataclass
from math import exp, fsum, isfinite
import json


@dataclass
class OnlineRead:
    maximum: float = float("-inf")
    mass: float = 0.0
    weighted: float = 0.0

    def add(self, score, value):
        new_max = max(score, self.maximum)
        old = exp(self.maximum - new_max)
        new = exp(score - new_max)
        self.mass = old * self.mass + new
        self.weighted = old * self.weighted + new * value
        self.maximum = new_max


def tile(t, n):
    """Half-open key/query ranges after producing t persistent entries."""
    width = t & -t
    return range(t-width, t), range(t, min(t+width, n))


def naive(xs, query_scale=1.0, recurrent=True):
    cache, outputs = [], []
    for x in xs:
        values = [*cache, x]  # temporary self pair is always the input
        scores = [query_scale*x*v for v in values]
        peak = max(scores)
        weights = [exp(score-peak) for score in scores]
        y = x + fsum(w*v for w, v in zip(weights, values)) / fsum(weights)
        outputs.append(y)
        cache.append(y if recurrent else x)
    return outputs


def tiled(xs, query_scale=1.0):
    """Returns outputs and abstract counts, not measured memory traffic."""
    xs = tuple(xs)
    if not isfinite(query_scale) or not all(map(isfinite, xs)):
        raise ValueError("inputs and query scale must be finite")
    states = [OnlineRead() for _ in xs]
    outputs = []
    key_loads = pairs = 0
    for i, x in enumerate(xs):
        state = states[i]
        state.add(query_scale*x*x, x)
        outputs.append(x + state.weighted/state.mass)
        # Visit each newly read key once per tile and reuse it for all tile queries.
        keys, queries = tile(i+1, len(xs))
        if queries:
            key_loads += len(keys)
            pairs += len(keys)*len(queries)
            for key in keys:
                value = outputs[key]
                for query in queries:
                    states[query].add(query_scale*xs[query]*value, value)
    return outputs, pairs, key_loads


def report():
    xs = (1, 0, 0, 0, 0, 0, 0, 0)
    ys, pairs, reads = tiled(xs, query_scale=0)
    return {
        "input": xs, "recurrent": ys,
        "input_cached": [round(y, 6) for y in naive(xs, 0, recurrent=False)],
        "off_diagonal_pairs": pairs, "naive_persistent_key_loads": pairs,
        "tiled_persistent_key_loads": reads,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
