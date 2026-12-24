"""A two-coordinate, one-latent illustration of GALA residual conditioning."""
from fractions import Fraction as F
import unittest


def quantize(value, step):
    return round(value / step) * step


def reconstruct(base, target, weights, residual_axis, conditioned):
    """Fixed base decoder; one coordinate of residual is retained."""
    bq = quantize(base, F(1))
    fp_prediction = [w * base for w in weights]
    q_prediction = [w * bq for w in weights]
    reference = q_prediction if conditioned else fp_prediction
    residual = target[residual_axis] - reference[residual_axis]
    rq = quantize(residual, F(1, 10))
    result = q_prediction[:]
    result[residual_axis] += rq
    return tuple(result)


def squared_error(target, result):
    return sum((a - b) ** 2 for a, b in zip(target, result))


BASE = F(7, 5)
TARGET = (F(19, 10), F(7, 5))


class Checks(unittest.TestCase):
    def test_rounding(self):
        self.assertEqual(quantize(BASE, F(1)), 1)

    def test_unconditioned(self):
        self.assertEqual(reconstruct(BASE, TARGET, (1, 1), 0, False),
                         (F(3, 2), 1))

    def test_conditioned(self):
        self.assertEqual(reconstruct(BASE, TARGET, (1, 1), 0, True),
                         (F(19, 10), 1))

    def test_error(self):
        errors = [squared_error(TARGET, reconstruct(BASE, TARGET, (1, 1), 0, q))
                  for q in (False, True)]
        self.assertEqual(errors, [F(8, 25), F(4, 25)])

    def test_orthogonal_noise(self):
        target = (F(7, 5), F(1, 2))
        a = reconstruct(BASE, target, (1, 0), 1, False)
        b = reconstruct(BASE, target, (1, 0), 1, True)
        self.assertEqual(a, b)
        self.assertEqual(squared_error(target, b), F(4, 25))

    def test_already_exact_base(self):
        self.assertEqual(reconstruct(F(1), TARGET, (1, 1), 0, False),
                         reconstruct(F(1), TARGET, (1, 1), 0, True))


def main():
    print("case\tconditioned\treconstruction\tsquared_error")
    for case, weights, target, axis in [
            ("overlap", (1, 1), TARGET, 0),
            ("orthogonal", (1, 0), (BASE, F(1, 2)), 1)]:
        for conditioned in (False, True):
            result = reconstruct(BASE, target, weights, axis, conditioned)
            pair = ",".join(f"{float(x):.2f}" for x in result)
            print(f"{case}\t{int(conditioned)}\t{pair}\t"
                  f"{float(squared_error(target, result)):.2f}")


if __name__ == "__main__":
    main()
