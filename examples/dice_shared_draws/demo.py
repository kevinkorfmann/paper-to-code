"""One-node, one-position illustration of synchronized Gumbel draws."""
from collections import Counter
import math
import random

TARGET = (1.2, 0.6, 0.0)
DRAFT = (1.0, 0.7, 0.1)
SEED = 448015
DRAWS = 8192


def winner(logits, noise):
    return max(range(len(logits)), key=lambda i: logits[i] + noise[i])


def draws(seed, n):
    rng = random.Random(seed)
    for _ in range(n):
        yield tuple(-math.log(-math.log(max(rng.random(), 2**-53))) for _ in TARGET)


def evaluate(n=DRAWS):
    counts = Counter()
    freq = Counter()
    for target_noise, unrelated_noise in zip(draws(SEED, n), draws(SEED+1, n)):
        token = winner(TARGET, target_noise)
        freq[token] += 1
        counts["logits only"] += token == winner(DRAFT, (0.0,)*len(DRAFT))
        counts["independent draws"] += token == winner(DRAFT, unrelated_noise)
        counts["shared draws"] += token == winner(DRAFT, target_noise)
    return counts, freq


def main():
    noise = (0.0, 1.0, 0.0)
    print(f"fixture: draft alone={winner(DRAFT, (0, 0, 0))}; "
          f"draft + draw={winner(DRAFT, noise)}; target + draw={winner(TARGET, noise)}")
    hits, freq = evaluate()
    print(f"seed={SEED}, trials={DRAWS}, target counts={[freq[i] for i in range(len(TARGET))]}")
    for method, count in hits.items():
        print(f"{method}: {count}/{DRAWS}")


if __name__ == "__main__":
    main()
