"""Two-dimensional toy for folding a per-key attention bias."""
from math import exp, log, sqrt
from statistics import mean


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def fit_direction(queries):
    """Solve the 2D ridge covariance system, then normalize mean projection."""
    mx, my = map(mean, zip(*queries, strict=True))
    xx = mean((x-mx)**2 for x, y in queries)
    yy = mean((y-my)**2 for x, y in queries)
    xy = mean((x-mx)*(y-my) for x, y in queries)
    ridge = .01 * (xx+yy) / 2
    # The common determinant from the inverse cancels on normalization.
    a = ((yy+ridge)*mx-xy*my, (xx+ridge)*my-xy*mx)
    scale = dot((mx, my), a)
    if scale <= 0:
        raise ValueError("toy requires nonzero query mean and positive spread")
    return tuple(x/scale for x in a)


def fold(keys, biases, u):
    return [tuple(x + sqrt(2)*b*d for x, d in zip(k, u, strict=True))
            for k, b in zip(keys, biases, strict=True)]


def attention(q, keys, values, biases=None):
    logits = [dot(q, k)/sqrt(2) for k in keys]
    if biases is not None:
        logits = [l+b for l, b in zip(logits, biases, strict=True)]
    weights = [exp(l-max(logits)) for l in logits]
    return dot(weights, values)/sum(weights)


QUERIES = [(1., -1.), (1., 1.)]
KEYS = [(0., 0.), (0., 0.)]
VALUES = [0., 1.]
BIAS = [0., log(3.)]


def main():
    u = fit_direction(QUERIES)
    keys = fold(KEYS, BIAS, u)
    print("q·u  explicit  folded  dropped")
    for q in [(1., 4.), (0., 4.), (2., 4.)]:
        print(f"{dot(q, u):.1f}  {attention(q, KEYS, VALUES, BIAS):.3f}"
              f"     {attention(q, keys, VALUES):.3f}   "
              f"{attention(q, KEYS, VALUES):.3f}")


if __name__ == "__main__":
    main()
