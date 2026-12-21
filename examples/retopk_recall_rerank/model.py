"""Small deterministic example of recalling indices and reranking them."""
from math import hypot


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def top(q, keys, ids, k=2):
    return tuple(sorted(ids, key=lambda i: (-dot(q, keys[i]), i))[:k])


def select(q, keys, cache, k=2, r=1, w=1, threshold=.99):
    sims = [dot(q, p) / (hypot(*q) * hypot(*p)) for p, _ in cache]
    neighbors = sorted(range(len(cache)), key=lambda i: (-sims[i], i))[:r]
    ids = set(range(max(0, len(keys) - w), len(keys)))
    for i in neighbors:
        ids.update(cache[i][1])
    fallback = not neighbors or sims[neighbors[0]] < threshold or len(ids) < k
    if fallback:
        ids = range(len(keys))
    return top(q, keys, ids, k), len(ids), fallback


def main():
    q = (1, 0)
    old = (1, .1)
    keys = [(3, 0), (2.9, 2), (10, -80), (4, -30)]
    cache = [(old, top(old, keys, range(3)))]
    assert cache[0][1] == (1, 0)
    assert select(q, keys, cache, w=0) == ((0, 1), 2, False)
    assert select(q, keys, cache) == ((3, 0), 3, False)
    assert select(q, keys, cache, threshold=.999) == ((2, 3), 4, True)
    assert select(q, keys, cache + [((1, -.1), (2,))], r=2) == ((2, 3), 4, False)
    print("5 checks passed")
    print(f"query cosine = {dot(q, old) / hypot(*old):.6f}")
    print("reuse:", select(q, keys, cache))
    print("fallback:", select(q, keys, cache, threshold=.999))


if __name__ == "__main__":
    main()
