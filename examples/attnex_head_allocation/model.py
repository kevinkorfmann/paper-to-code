"""Greedy allocation of index heads from synthetic coverage curves."""
from fractions import Fraction


def allocate(heads, curves, target):
    """Raise one layer by one tested head count at a time."""
    if target > sum(row[-1] for row in curves):
        raise ValueError("unreachable coverage target")
    # Drop a middle point when the next slope is at least the last.
    hulls = []
    for row in curves:
        hull = []
        for point in zip(heads, row, strict=True):
            while len(hull) >= 2:
                (a, x), (b, y) = hull[-2:]
                c, z = point
                if Fraction(y-x, b-a) > Fraction(z-y, c-b):
                    break
                hull.pop()
            hull.append(point)
        hulls.append(hull)
    levels = [0] * len(curves)
    coverage = sum(row[0] for row in curves)
    while coverage < target:
        options = [i for i, j in enumerate(levels) if j + 1 < len(hulls[i])]

        def gain(i):
            j = levels[i]
            (a, x), (b, y) = hulls[i][j:j+2]
            return Fraction(y-x, b-a)

        i = max(options, key=gain)  # stable tie break: first layer
        j = levels[i]
        coverage += hulls[i][j+1][1] - hulls[i][j][1]
        levels[i] += 1
    return tuple(h[j][0] for h, j in zip(hulls, levels, strict=True)), coverage


def main():
    heads = (2, 4, 8)
    curves = ((60, 85, 86), (40, 80, 99))
    assigned, coverage = allocate(heads, curves, 180)
    assert (assigned, coverage) == ((4, 8), 184)
    assert allocate(heads, curves, 100) == ((2, 2), 100)
    assert allocate(heads, curves, 185) == ((8, 8), 185)
    assert allocate(heads, ((0, 5, 5), (0, 0, 12)), 12) == ((4, 8), 17)
    try:
        allocate(heads, curves, 186)
    except ValueError:
        pass
    else:
        raise AssertionError("unreachable target was accepted")
    print("5 checks passed")
    print(f"uniform: heads=(8, 8), mean coverage={185/2:.1f}%")
    print(f"greedy: heads={assigned}, mean coverage={coverage/2:.1f}%")


if __name__ == "__main__":
    main()
