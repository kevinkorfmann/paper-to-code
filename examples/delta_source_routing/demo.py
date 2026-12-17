"""One-token source-only contrast for depth-wise softmax routing."""
import math
import sys
import unittest


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def cumulative(initial, updates):
    states = []
    for update in updates:
        initial = add(initial, update)
        states.append(initial)
    return states


def route(sources, query, eps=1e-6):
    """Score RMS-normalized keys, mix raw values over the source axis."""
    if not sources or not query or eps <= 0:
        raise ValueError("need sources, a nonempty query, and positive epsilon")
    logits = []
    for source in sources:
        rms = math.sqrt(math.fsum(x * x for x in source) / len(query) + eps)
        logits.append(math.fsum(x * q / rms for x, q in
                                zip(source, query, strict=True)))
    peak = max(logits)
    mass = [math.exp(x - peak) for x in logits]
    total = math.fsum(mass)
    weights = tuple(m / total for m in mass)
    value = tuple(math.fsum(w * source[j] for w, source in
                            zip(weights, sources, strict=True))
                  for j in range(len(query)))
    return weights, value


def lines():
    deltas = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    query = (3, 0)
    states = cumulative((0, 100), deltas)
    for label, sources in (("states", states), ("deltas", deltas)):
        weights, value = route(sources, query)
        yield (f"{label}: first={weights[0]:.3f}, "
               f"mixture=({value[0]:.3f}, {value[1]:.3f})")


EXPECTED = ("states: first=0.258, mixture=(0.258, 100.247)",
            "deltas: first=0.972, mixture=(0.972, 0.000)")


class TestRouting(unittest.TestCase):
    def test_cumulative(self):
        self.assertEqual(cumulative((0, 10), [(1, 0), (-1, 0)]),
                         [(1, 10), (0, 10)])

    def test_normalizes_keys_not_values(self):
        p, y = route([(0, 2), (0, 4)], (2, 0))
        self.assertEqual(p, (0.5, 0.5))
        self.assertEqual(y, (0.0, 3.0))

    def test_stability(self):
        p, _ = route([(1, 0), (-1, 0)], (1000, 0))
        self.assertEqual(p, (1.0, 0.0))

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            route([(1, 0)], (1,))

    def test_replay(self):
        self.assertEqual(tuple(lines()), EXPECTED)


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
    elif sys.argv[1:]:
        raise SystemExit("usage: python demo.py [--test]")
    else:
        print(*lines(), sep="\n")
