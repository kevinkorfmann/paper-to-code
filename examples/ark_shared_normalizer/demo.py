"""Scalar causal Ark readout with prescribed key routes (stdlib only)."""
from dataclasses import dataclass
import json
from math import exp, fsum, prod


@dataclass(frozen=True)
class Token:
    q: float
    k: float
    v: float
    retain: bool
    decay: float


def phi(x):
    return 1 + x if x >= 0 else exp(x)


def dense(tokens):
    """Direct causal sums; independent of the cache and recurrence."""
    result = []
    for t, query in enumerate(tokens):
        weights = [
            (exp(query.q * key.k) if key.retain else phi(query.q) * phi(key.k))
            * prod(x.decay for x in tokens[j + 1:t + 1])
            for j, key in enumerate(tokens[:t + 1])
        ]
        result.append(fsum(w * key.v for w, key in zip(weights, tokens))
                      / fsum(weights))
    return result


def streamed(tokens):
    z = s = 0.0
    cache = []
    rows = []
    for x in tokens:
        z *= x.decay
        s *= x.decay
        cache = [(k, v, weight * x.decay) for k, v, weight in cache]
        if x.retain:
            cache.append((x.k, x.v, 1.0))
        else:
            z += phi(x.k)
            s += phi(x.k) * x.v
        weights = [exp(x.q * k) * weight for k, _, weight in cache]
        a = fsum(weights)
        b = phi(x.q) * z
        na = fsum(w * item[1] for w, item in zip(weights, cache))
        nb = phi(x.q) * s
        rows.append({
            "cached_keys": len(cache),
            "exponential_mass": a,
            "linear_mass": b,
            "joint_output": (na + nb) / (a + b),
            "equal_branch_output": (na/a + nb/b)/2 if a and b else None,
        })
    return rows


FIXTURE = (
    Token(0, 0, 10, True, 1),
    Token(0, 0, 0, False, 0.25),
    Token(1, 0, 2, False, 0.5),
    Token(-1, 0.5, 6, True, 0.75),
)


if __name__ == "__main__":
    print(json.dumps([
        {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
        for row in streamed(FIXTURE)
    ], indent=2))
