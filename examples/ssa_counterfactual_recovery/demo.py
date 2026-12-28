"""Small deterministic counterfactual retention experiment; standard library only."""
from dataclasses import dataclass
from fractions import Fraction
import unittest


@dataclass(frozen=True)
class Chunk:
    name: str
    keep: int
    mass: int
    value: int


def replay(chunks, capacity, forced=()):
    """Evict the lowest fixed keep priority, protecting forced chunks once seen."""
    if capacity < 1:
        raise ValueError("positive capacity required")
    names = {c.name for c in chunks}
    protected = set(forced)
    if len(names) != len(chunks) or not protected <= names:
        raise ValueError("unique chunk names and known forced names required")
    if len(protected) > capacity or any(c.mass <= 0 for c in chunks):
        raise ValueError("invalid capacity or attention mass")
    residents = []
    history = []
    for c in chunks:
        residents.append(c)
        if len(residents) > capacity:
            victim = min((x for x in residents if x.name not in protected),
                         key=lambda x: (x.keep, x.name))
            residents.remove(victim)
        history.append(tuple(x.name for x in residents))
    return tuple(residents), tuple(history)


def read(residents):
    """Scalar softmax attention with supplied positive exp(logit) masses."""
    if not residents:
        raise ValueError("empty memory")
    return Fraction(sum(c.mass * c.value for c in residents),
                    sum(c.mass for c in residents))


def recover(chunks, capacity, target):
    """Try one previously discarded chunk at a time (training-only oracle)."""
    original, _ = replay(chunks, capacity)
    if read(original) >= target:
        return {}
    kept = {c.name for c in original}
    result = {}
    for c in chunks:
        if c.name not in kept:
            alternative, _ = replay(chunks, capacity, (c.name,))
            output = read(alternative)
            result[c.name] = (tuple(x.name for x in alternative),
                              output, output >= target)
    return result


SINGLE = (Chunk("A", 0, 9, 1), Chunk("B", 2, 1, 0), Chunk("C", 3, 1, 0))
DOUBLE = (Chunk("A", 0, 1, 1), Chunk("D", 1, 1, 1),
          Chunk("B", 2, 1, 0), Chunk("C", 3, 1, 0))


def main():
    print("fixture\tprotected\tresident\toutput\taccepted")
    for label, chunks, target in (
        ("single", SINGLE, Fraction(9, 10)),
        ("double", DOUBLE, Fraction(1)),
    ):
        base, _ = replay(chunks, 2)
        print(label, "-", ",".join(c.name for c in base), read(base),
              read(base) >= target, sep="\t")
        for name, (kept, out, accepted) in recover(chunks, 2, target).items():
            print(label, name, ",".join(kept), out, accepted, sep="\t")
        if label == "double":
            both, _ = replay(chunks, 2, ("A", "D"))
            print(label, "A,D", ",".join(c.name for c in both), read(both),
                  read(both) >= target, sep="\t")


class Tests(unittest.TestCase):
    def test_base_eviction(self):
        kept, hist = replay(SINGLE, 2)
        self.assertEqual(hist, (("A",), ("A", "B"), ("B", "C")))
        self.assertEqual(read(kept), 0)

    def test_recovery_with_same_capacity(self):
        self.assertEqual(recover(SINGLE, 2, Fraction(9, 10)),
                         {"A": (("A", "C"), Fraction(9, 10), True)})
        _, hist = replay(SINGLE, 2, ("A",))
        self.assertTrue(all(len(x) <= 2 for x in hist))

    def test_no_future_access(self):
        _, hist = replay(DOUBLE, 2, ("D",))
        for i, stage in enumerate(hist):
            self.assertLessEqual(set(stage), {c.name for c in DOUBLE[:i+1]})
        self.assertNotIn("D", hist[0])

    def test_single_interventions_can_miss_joint_credit(self):
        self.assertEqual(recover(DOUBLE, 2, Fraction(1)),
                         {"A": (("A", "C"), Fraction(1, 2), False),
                          "D": (("D", "C"), Fraction(1, 2), False)})
        both, _ = replay(DOUBLE, 2, ("A", "D"))
        self.assertEqual(read(both), 1)

    def test_already_successful_not_replayed(self):
        self.assertEqual(recover(SINGLE, 2, Fraction(0)), {})

    def test_invalid_inputs(self):
        for capacity, forced in [(0, ()), (1, ("A", "B")), (2, ("X",))]:
            with self.assertRaises(ValueError):
                replay(SINGLE, capacity, forced)
        with self.assertRaises(ValueError):
            replay(SINGLE + (SINGLE[0],), 2)
        with self.assertRaises(ValueError):
            replay((Chunk("x", 1, 0, 0),), 2)
        with self.assertRaises(ValueError):
            read(())


if __name__ == "__main__":
    main()
