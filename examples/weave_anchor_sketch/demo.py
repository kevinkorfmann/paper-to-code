"""Exact skinny projections of a scalar-decay recurrent residual."""
from fractions import Fraction as F
import json


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def columns(m):
    return zip(*m, strict=True)


def project(m, omega, psi):
    return ([dot(row, omega) for row in m],
            [dot(psi, col) for col in columns(m)])


def update(y, z, ay, az, d, left, right, omega, psi):
    """Update width-one sketches; never materialize the dense residual."""
    rw, pl = dot(right, omega), dot(psi, left)
    return ([d * a + (d - 1) * b + u * rw
             for a, b, u in zip(y, ay, left, strict=True)],
            [d * a + (d - 1) * b + pl * v
             for a, b, v in zip(z, az, right, strict=True)])


def dense_step(state, d, left, right):
    return [[d * h + u * v for h, v in zip(row, right, strict=True)]
            for row, u in zip(state, left, strict=True)]


A = [[4, 2, 0], [1, 3, 1], [0, 0, 2]]
OMEGA = [1, 0, 0]
PSI = [1, 0, 0]
STEPS = [(F(1, 2), [2, 0, 1], [1, -1, 0]),
         (F(3, 4), [0, 1, 1], [1, 1, -1]),
         (F(1), [1, 1, 0], [2, -1, 1])]


def trace():
    y = z = [0] * len(A)
    ay, az = project(A, OMEGA, PSI)
    out = []
    for d, left, right in STEPS:
        y, z = update(y, z, ay, az, d, left, right, OMEGA, PSI)
        out.append((y, z))
    return out


if __name__ == "__main__":
    print(json.dumps(trace(), default=str, indent=2))
