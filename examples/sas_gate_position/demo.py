"""Scalar attention with a unit-gated current block and normalized history."""
from math import exp, fsum, log


def softmax(scores):
    offset = max(scores)
    weights = [exp(x - offset) for x in scores]
    total = fsum(weights)
    return [w / total for w in weights]


def attention(blocks, history_scores, *, inner=True):
    """Blocks are nonempty sequences of (logit, scalar value); current is last."""
    if len(blocks) != len(history_scores) + 1 or not all(blocks):
        raise ValueError("Supply one score per history block and a current block")
    gates = (softmax(history_scores) if history_scores else []) + [1.0]
    tokens = [(logit, value, gate) for block, gate in zip(blocks, gates)
              for logit, value in block]
    if inner:
        # Shift before exponentiation, including the gate in the stable logits.
        bias = [z + log(g) if g else float("-inf") for z, _, g in tokens]
        probabilities = softmax(bias)
        return fsum(p * v for p, (_, v, _) in zip(probabilities, tokens))
    probabilities = softmax([z for z, _, _ in tokens])
    return fsum(p * v * g for p, (_, v, g) in zip(probabilities, tokens))


def main():
    blocks = [[(0, 0)], [(0, 0)], [(0, 1)]]
    print("Equal history scores, all attention logits zero")
    print(f"Current-token value readout, inner gate: {attention(blocks, [0, 0]):.3f}")
    print(f"Current-token value readout, outer gate: {attention(blocks, [0, 0], inner=False):.3f}")
    print(f"Inner readout after +1000 score shift:  {attention(blocks, [1000, 1000]):.3f}")


if __name__ == "__main__":
    main()
