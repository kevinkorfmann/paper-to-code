"""Two-layer scalar toy for entropy-triggered cache refresh."""
from dataclasses import dataclass, field
import json
from math import exp, fsum, log

TOKENS = (4.0, -1.0, 0.0)


def distribution(score):
    """Stable softmax of the two logits (score, -score)."""
    peak = abs(score)
    weights = (exp(score - peak), exp(-score - peak))
    return tuple(w / sum(weights) for w in weights)


def entropy(probs):
    return -fsum(p * log(p) for p in probs if p > 0)


def dense_read(cache):
    # Fixed positive weights are equivalent to softmax of log(1), log(2), ...
    total = sum(range(1, len(cache) + 1))
    return fsum(i * v for i, v in enumerate(cache, start=1)) / total


@dataclass
class Decoder:
    tokens: list[float] = field(default_factory=list)
    cache: list[float] = field(default_factory=list)
    clean_prefix: int = 0

    def append_sparse(self, token):
        # Both layers use only the last position on a sparse step.
        self.tokens.append(token)
        self.cache.append(token)
        return token

    def refresh(self):
        # Recompute the unrefreshed suffix with causal full-prefix means,
        # then keep the repaired values available to future steps.
        running = fsum(self.tokens[:self.clean_prefix])
        for i in range(self.clean_prefix, len(self.tokens)):
            running += self.tokens[i]
            self.cache[i] = running / (i + 1)
        self.clean_prefix = len(self.tokens)
        return dense_read(self.cache)

    def advance(self, token, *, threshold=0.5, min_gap=2):
        sparse_score = self.append_sparse(token)
        h = entropy(distribution(sparse_score))
        repaired = h > threshold and len(self.tokens) - self.clean_prefix >= min_gap
        return (self.refresh() if repaired else sparse_score), h, repaired


def run_demo():
    decoder = Decoder()
    for token in TOKENS[:-1]:
        decoder.advance(token)
    last = decoder.append_sparse(TOKENS[-1])
    stale_dense = dense_read(decoder.cache)
    h = entropy(distribution(last))
    dense_after = decoder.refresh()
    policy = Decoder()
    steps = [policy.advance(x) for x in TOKENS]
    result = {
        "sparse_entropy_nats": round(h, 6),
        "triggered_steps_1_based": [i for i, s in enumerate(steps, 1) if s[2]],
    }
    for label, score in (("sparse", last), ("dense_stale", stale_dense),
                         ("sparse_repaired", decoder.cache[-1]),
                         ("dense_repaired", dense_after)):
        result[label] = {"score": round(score, 6),
                         "p_token_0": round(distribution(score)[0], 6)}
    return result


if __name__ == "__main__":
    print(json.dumps(run_demo(), sort_keys=True, indent=2))
