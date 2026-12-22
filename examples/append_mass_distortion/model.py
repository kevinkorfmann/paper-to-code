"""A fixed-query scalar demo of hidden partition mass after appending."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class State:
    numerator: float
    mass: float

    @property
    def output(self):
        return self.numerator / self.mass

    def append(self, suffix):
        return State(self.numerator + suffix.numerator, self.mass + suffix.mass)


def state(logits, values):
    # Modest synthetic logits only; not a production stable softmax kernel.
    assert len(logits) == len(values) and logits
    weights = [math.exp(x) for x in logits]
    return State(sum(w * v for w, v in zip(weights, values)), sum(weights))


def suffix(mass, value):
    assert mass >= 0
    return State(mass * value, mass)


def continuation_error(a, b, mass, value):
    x = suffix(mass, value)
    return abs(a.append(x).output - b.append(x).output)


def peak_mass_equal_output(a, b):
    """Positive suffix mass maximizing the mixing discrepancy, if outputs agree."""
    assert math.isclose(a.output, b.output, abs_tol=1e-12)
    return math.sqrt(a.mass * b.mass)


def fixture():
    # A common offset on historical scores leaves the prefix softmax unchanged.
    values = [0.0, 1.0]
    return state([math.log(2)] * 2, values), state([math.log(8)] * 2, values)


def formatted(x):
    # Avoid a platform-dependent sign on rounded zero.
    return f"{(0.0 if abs(x) < 0.5e-6 else x):+.6f}"


def main():
    a, b = fixture()
    print(f"prefix outputs: {a.output:.6f} {b.output:.6f}")
    print(f"prefix masses: {a.mass:.6f} {b.mass:.6f}")
    print("suffix mass | exact | shifted | absolute error")
    for s in (0, 1, 8, 64):
        x = suffix(s, -1.0)
        print(f"{s:11d} | {formatted(a.append(x).output)} | {formatted(b.append(x).output)} | {continuation_error(a, b, s, -1.0):.6f}")
    print(f"peak suffix mass: {peak_mass_equal_output(a, b):.6f}")
    corrected = State(b.output * a.mass, a.mass)
    print(f"mass-corrected error at peak: {continuation_error(a, corrected, 8, -1.0):.6f}")


if __name__ == "__main__":
    main()
