"""One-lineage probabilities across two same-time mass migrations."""
import unittest
import msprime
import numpy as np


def probabilities(reverse=False, p=0.5):
    dem = msprime.Demography()
    for name in ("A", "B", "C"):
        dem.add_population(name=name, initial_size=1000)
    pulses = [("A", "B"), ("B", "C")]
    if reverse:
        pulses.reverse()
    for source, dest in pulses:
        dem.add_mass_migration(time=10, source=source, dest=dest, proportion=p)
    dem.sort_events()  # stable: preserves the order of tied events
    return dem.debug().lineage_probabilities([0, 10, 10.1])[:, 0, :]


def main():
    print("order\ttime\tA\tB\tC")
    for reverse, name in [(False, "A>B then B>C"), (True, "B>C then A>B")]:
        for time, row in zip([0, 10, 10.1], probabilities(reverse)):
            print(f"{name}\t{time:g}\t" + "\t".join(f"{p:.2f}" for p in row))


class Checks(unittest.TestCase):
    def test_before_events(self):
        for reverse in [False, True]:
            np.testing.assert_allclose(probabilities(reverse)[:2], [[1, 0, 0], [1, 0, 0]])

    def test_chain(self):
        np.testing.assert_allclose(probabilities()[-1], [0.5, 0.25, 0.25])

    def test_reversed(self):
        np.testing.assert_allclose(probabilities(True)[-1], [0.5, 0.5, 0])

    def test_normalization(self):
        for reverse in [False, True]:
            np.testing.assert_allclose(probabilities(reverse).sum(axis=1), 1)

    def test_nonhalf_pulse(self):
        np.testing.assert_allclose(probabilities(p=0.2)[-1], [0.8, 0.16, 0.04])


if __name__ == "__main__":
    main()
