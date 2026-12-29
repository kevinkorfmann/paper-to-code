"""Scalar demonstration of Delta-Softmax page erasure and hard eviction."""
import math
import unittest


def erasure(cosine, margin, beta, gamma):
    """Nonnegative decrement of log survival (Guo et al., Eq. 2)."""
    if not (-1 <= cosine <= 1 and 0 < margin < 1
            and math.isfinite(beta) and beta >= 0 and 0 <= gamma < 1):
        raise ValueError("invalid erasure inputs")
    return beta * gamma * (max(0.0, cosine - margin) / (1 - margin)) ** 2


def log_survival(closed_at, similarities, margin, beta, gamma):
    """A page can only be erased by tokens strictly after closure."""
    if len(similarities) != len(beta) or closed_at < 0:
        raise ValueError("invalid time series")
    return -sum(erasure(s, margin, b, gamma)
                for t, (s, b) in enumerate(zip(similarities, beta), start=1)
                if t > closed_at)


def read(logits, values, survival, cutoff=None):
    """Fixed scalar query, one scalar value per page, one KV head."""
    if (not logits or len(logits) != len(values)
            or len(logits) != len(survival) or any(x > 0 for x in survival)
            or (cutoff is not None and not 0 < cutoff < 1)):
        raise ValueError("invalid read inputs")
    kept = [i for i, s in enumerate(survival)
            if cutoff is None or s >= math.log(cutoff)]
    if not kept:
        raise ValueError("read requires at least one surviving page")
    scores = [logits[i] + survival[i] for i in kept]
    m = max(scores)
    mass = [math.exp(s - m) for s in scores]
    z = sum(mass)
    weights = [0.0] * len(logits)
    for i, w in zip(kept, mass):
        weights[i] = w / z
    return sum(w * v for w, v in zip(weights, values)), tuple(weights)


def fixture():
    # Both pages receive the same four post-closure erasure queries.
    # Hot matches exactly; cold lies below the margin; current page protected.
    b = [0.0, 0.0] + [math.log(10)] * 4
    hot = log_survival(1, [1] * 6, 0.8, b, 0.5)
    cold = log_survival(2, [0.6] * 6, 0.8, b, 0.5)
    return (hot, cold, 0.0)


def main():
    survival = fixture()
    print("page\tsurvival")
    for name, log_s in zip(("hot", "cold", "current"), survival):
        print(f"{name}\t{math.exp(log_s):.6f}")
    print("query\tsoft_output\thard_output\tremoved_attention_mass")
    for label, logit in (("equal_logits", 0), ("boosted_hot", math.log(1000))):
        soft, weights = read([logit, 0, 0], [1, 0, 0], survival)
        hard, _ = read([logit, 0, 0], [1, 0, 0], survival, cutoff=0.02)
        print(f"{label}\t{soft:.6f}\t{hard:.6f}\t{weights[0]:.6f}")


class Tests(unittest.TestCase):
    def test_threshold_and_gate(self):
        self.assertEqual(erasure(0.8, 0.8, 10, 0.5), 0)
        self.assertEqual(erasure(-1, 0.8, 10, 0.5), 0)
        self.assertEqual(erasure(1, 0.8, 10, 0), 0)
        self.assertAlmostEqual(erasure(0.9, 0.8, 10, 0.5), 1.25)

    def test_causal_page_closure(self):
        # Pre-closure matches must not harm a completed page.
        self.assertEqual(log_survival(2, [1, 1, 0], 0.8, [10]*3, 0.5), 0)
        self.assertEqual(log_survival(3, [1, 1, 1], 0.8, [10]*3, 0.5), 0)

    def test_selective_survival(self):
        hot, cold, current = fixture()
        self.assertAlmostEqual(math.exp(hot), 0.01)
        self.assertEqual(cold, 0)
        self.assertEqual(current, 0)

    def test_read_and_eviction(self):
        soft, weights = read([0]*3, [1, 0, 0], fixture())
        hard, hard_weights = read([0]*3, [1, 0, 0], fixture(), .02)
        self.assertAlmostEqual(soft, .01/2.01)
        self.assertAlmostEqual(sum(weights), 1)
        self.assertEqual(hard, 0)
        self.assertEqual(hard_weights, (0, .5, .5))

    def test_content_logit_can_outweigh_decay(self):
        soft, weights = read([math.log(1000), 0, 0], [1, 0, 0], fixture())
        hard, _ = read([math.log(1000), 0, 0], [1, 0, 0], fixture(), .02)
        self.assertAlmostEqual(soft, 10/12)
        self.assertAlmostEqual(weights[0], 10/12)
        self.assertEqual(hard, 0)

    def test_cutoff_strict_and_invalid(self):
        _, weights = read([0, 0], [1, 0], [math.log(.02), 0], .02)
        self.assertGreater(weights[0], 0)
        with self.assertRaises(ValueError):
            erasure(1, 1, 1, .5)
        with self.assertRaises(ValueError):
            read([0], [1], [-10], .02)


if __name__ == "__main__":
    main()
