"""One-head corrective prefix attention with fixed candidate shortlists."""
import argparse
import json
from math import exp, tanh
from pathlib import Path


def weight(energy):
    return exp(8.0 * tanh(energy / 8.0))


def direct(shortlists, unary, local, pair):
    """Recompute pair interactions for the chosen prefix at each step."""
    slots, scores = [0], []
    for i in range(1, len(shortlists)):
        row = []
        prev = shortlists[i - 1][slots[-1]]
        for k, token in enumerate(shortlists[i]):
            n, d = 0.0, 1.0  # null slot: mass 1, value 0
            for j in range(i - 1):
                e, value = pair(i, token, j, shortlists[j][slots[j]])
                a = weight(e)
                n += a * value
                d += a
            row.append(unary[i][k] + local(i, token, prev) + n / d)
        slots.append(max(range(len(row)), key=row.__getitem__))
        scores.append(tuple(row))
    return tuple(slots), tuple(scores)


def compile_tables(shortlists, local, pair):
    adjacent, history = {}, {}
    for i in range(1, len(shortlists)):
        for k, token in enumerate(shortlists[i]):
            for l, previous in enumerate(shortlists[i - 1]):
                adjacent[i, k, l] = local(i, token, previous)
            for j in range(i - 1):
                for l, previous in enumerate(shortlists[j]):
                    e, value = pair(i, token, j, previous)
                    a = weight(e)
                    history[i, k, j, l] = (a, a * value)
    return adjacent, history


def compiled(shortlists, unary, adjacent, history):
    """Greedy selection using only lookups into already-built tables."""
    n = [[0.0] * len(row) for row in shortlists]
    d = [[1.0] * len(row) for row in shortlists]
    slots, scores = [0], []

    def advance(j, l):
        for i in range(j + 2, len(shortlists)):
            for k in range(len(shortlists[i])):
                a, b = history[i, k, j, l]
                n[i][k] += b
                d[i][k] += a

    advance(0, 0)
    for i in range(1, len(shortlists)):
        row = tuple(u + adjacent[i, k, slots[-1]] + n[i][k] / d[i][k]
                    for k, u in enumerate(unary[i]))
        z = max(range(len(row)), key=row.__getitem__)
        slots.append(z)
        scores.append(row)
        advance(i, z)
    return tuple(slots), tuple(scores)


SHORTLISTS = (("The",), ("cats", "cat"), ("often",), ("runs", "run"))


def local(i, token, prev):
    # Both verb candidates have the same predecessor, "often".
    return 0.25 if i == 2 and token == "often" and prev == "cats" else 0.0


def pair(i, token, j, prev):
    agrees = (prev, token) in {("cats", "run"), ("cat", "runs")}
    return 0.0, 6.0 if i == 3 and j == 1 and agrees else 0.0


def fixture(number):
    first = (1.0, 0.0) if number == "plural" else (0.0, 1.0)
    return ((0.0,), first, (0.0,), (1.0, 0.0))


def output():
    results = {}
    tables = compile_tables(SHORTLISTS, local, pair)
    for number in ("plural", "singular"):
        u = fixture(number)
        slots, scores = compiled(SHORTLISTS, u, *tables)
        local_slots, _ = direct(SHORTLISTS, u, local, lambda *args: (0.0, 0.0))
        results[number] = {
            "history": [row[k] for row, k in zip(SHORTLISTS, slots)],
            "local_only": [row[k] for row, k in zip(SHORTLISTS, local_slots)],
            "verb_scores": dict(zip(SHORTLISTS[-1], scores[-1])),
        }
    return json.dumps(results, indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-sample", action="store_true")
    args = parser.parse_args()
    actual = output().encode("utf-8")
    if args.check_sample:
        if actual != Path(__file__).with_name("sample_output.json").read_bytes():
            raise SystemExit("output differs from sample")
        print("sample matches exactly")
    else:
        print(actual.decode("utf-8"), end="")
