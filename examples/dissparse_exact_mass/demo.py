"""Exact token-level top-p selection as an oracle for sparse attention."""
import json
import math


def probabilities(logits):
    if not logits or any(math.isnan(x) or x == math.inf for x in logits):
        raise ValueError("Expected finite scores or negative-infinity masks")
    peak = max(logits)
    if peak == -math.inf:
        raise ValueError("All tokens are masked")
    exp = [math.exp(x - peak) for x in logits]
    den = math.fsum(exp)
    return [x / den for x in exp]


def ranked(logits, weights):
    return sorted((i for i, w in enumerate(weights) if w > 0),
                  key=lambda i: (-logits[i], i))


def select_top_p(logits, weights, target):
    if not 0 < target <= 1:
        raise ValueError("Mass target must be in (0, 1]")
    order = ranked(logits, weights)
    if target == 1:
        return order
    keep = []
    for i in order:
        keep.append(i)
        if math.fsum(weights[j] for j in keep) >= target:
            break
    return keep


def readout(weights, values, keep):
    mass = math.fsum(weights[i] for i in keep)
    return math.fsum(weights[i] * values[i] for i in keep) / mass


def example():
    out = {}
    fixtures = {
        "peaky": ([0.91, 0.03, 0.02, 0.01, 0.01, 0.01, 0.005, 0.005],
                  [1, 0, 0, 0, 0, 0, 0, 0]),
        "diffuse": ([0.125] * 8, [1, 1, 1, 0, 0, 0, 0, 0]),
    }
    for name, (masses, values) in fixtures.items():
        logits = list(map(math.log, masses))
        w = probabilities(logits)
        dense = readout(w, values, range(len(w)))
        out[name] = {"dense": round(dense, 6)}
        for rule, chosen in (("top_k_3", ranked(logits, w)[:3]),
                             ("top_p_0.9", select_top_p(logits, w, 0.9))):
            mass = math.fsum(w[i] for i in chosen)
            delta = abs(dense - readout(w, values, chosen))
            out[name][rule] = {
                "tokens": len(chosen),
                "retained_mass": round(mass, 6),
                "absolute_error": round(delta, 6),
                "scalar_error_bound": round((1 - mass) * (max(values) - min(values)), 6),
            }
    return out


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))
