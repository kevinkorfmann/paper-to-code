"""Single-position speculative verification with a temperature-scaled draft."""
import json
import math


def scale(draft, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    logits = [math.log(x) if x else -math.inf for x in draft]
    high = max(logits)
    weights = [math.exp((x - high) / temperature) for x in logits]
    return tuple(w / math.fsum(weights) for w in weights)


def verify(target, draft):
    """Enumerate probability mass, including the rejection correction."""
    accepted = tuple(min(p, q) for p, q in zip(target, draft, strict=True))
    rejection = math.fsum(max(q-p, 0) for p, q in zip(target, draft))
    deficit = tuple(max(p-q, 0) for p, q in zip(target, draft))
    normalizer = math.fsum(deficit)
    correction = tuple(d/normalizer for d in deficit) if normalizer else None
    emitted = tuple(a + rejection * r for a, r in zip(accepted, correction)
                    ) if correction is not None else accepted
    return math.fsum(accepted), emitted


def main():
    cases = {
        "target_sharper": ((.70, .20, .10), (.48, .32, .20)),
        "target_flatter": ((.48, .32, .20), (.70, .20, .10)),
    }
    output = {}
    for name, (p, q) in cases.items():
        rows = []
        for t in (.25, .5, 1., 2.):
            accept, emitted = verify(p, scale(q, t))
            rows.append({"draft_temperature": t, "accept": round(accept, 6),
                         "emitted": [round(x, 6) for x in emitted]})
        output[name] = rows
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
