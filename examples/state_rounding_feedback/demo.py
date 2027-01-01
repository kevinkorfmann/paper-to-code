"""Exact scalar toy for repeated state rounding and error feedback."""
from fractions import Fraction as F
import unittest


def quantize(value, step=F(1)):
    """Fixed, unbounded grid, nearest with ties to even."""
    if step <= 0:
        raise ValueError('step must be positive')
    return round(F(value) / step) * step


def trajectory(updates, decay=F(1), step=F(1), initial=F(0)):
    """Yield the full-precision, plain-quantized and feedback states.

    Residual is added after the state transition and before storage, as
    in Shin (2026), Eq. 11. The readout is the quantized state, not the
    residual-corrected value. The initial state must already be on-grid.
    """
    if not 0 <= decay <= 1:
        raise ValueError('decay must be in [0, 1]')
    if quantize(initial, step) != initial:
        raise ValueError('initial state must be on-grid')
    exact = plain = feedback = F(initial)
    residual = F(0)
    for t, update in enumerate(updates, start=1):
        u = F(update)
        exact = decay * exact + u
        plain = quantize(decay * plain + u, step)
        proposal = decay * feedback + u + residual
        feedback = quantize(proposal, step)
        residual = proposal - feedback
        yield t, exact, plain, feedback, residual


def demo():
    rows = [('case', 't', 'exact', 'plain_RTN', 'with_feedback', 'residual')]
    for name, updates, decay in (
        ('small_writes', [F(1, 10)] * 10, F(1)),
        ('decay', [F(1, 4)] * 3, F(1, 2)),
    ):
        for row in trajectory(updates, decay):
            rows.append((name, *row))
    return '\n'.join('\t'.join(map(str, row)) for row in rows)


class StateRoundingTests(unittest.TestCase):
    def test_rounding_is_idempotent(self):
        for value in (F(i, 7) for i in range(-30, 31)):
            q = quantize(value, F(1, 3))
            self.assertEqual(quantize(q, F(1, 3)), q)
            self.assertLessEqual(abs(value - q), F(1, 6))

    def test_ties_to_even(self):
        self.assertEqual([quantize(F(i, 2)) for i in (-5, -3, -1, 1, 3, 5)],
                         [-2, -2, 0, 0, 2, 2])

    def test_small_writes_freeze_but_feedback_recovers(self):
        rows = list(trajectory([F(1, 10)] * 10))
        self.assertTrue(all(plain == 0 for _, _, plain, _, _ in rows))
        self.assertEqual(rows[-1], (10, 1, 0, 1, 0))

    def test_additive_invariant_and_error_bound(self):
        step = F(1, 3)
        updates = [F((i * 17) % 23 - 11, 37) for i in range(100)]
        for _, exact, _, stored, residual in trajectory(updates, step=step):
            self.assertEqual(exact, stored + residual)
            self.assertLessEqual(abs(exact - stored), step / 2)

    def test_no_write_no_new_rounding_error(self):
        self.assertEqual(list(trajectory([0] * 20, initial=F(2)))[-1],
                         (20, 2, 2, 2, 0))

    def test_decay_counterexample(self):
        # The undamped residual is not the true state error under decay.
        t, exact, plain, stored, residual = list(
            trajectory([F(1, 4)] * 3, decay=F(1, 2)))[-1]
        self.assertEqual((t, exact, plain, stored, residual),
                         (3, F(7, 16), 0, 1, F(-1, 4)))
        self.assertGreater(abs(stored - exact), abs(plain - exact))
        self.assertNotEqual(stored + residual, exact)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            quantize(F(2), F(0))
        with self.assertRaises(ValueError):
            list(trajectory([1], decay=F(2)))
        with self.assertRaises(ValueError):
            list(trajectory([1], initial=F(1, 4)))


if __name__ == '__main__':
    print(demo())
