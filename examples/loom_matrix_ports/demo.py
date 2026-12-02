"""Exact integer illustration of Loom's two same-token matrix ports."""
from itertools import product
import json


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def read_writes(keys, values, queries):
    """Sum key/value outer products, then read each row query against memory."""
    writes = list(zip(keys, values, strict=True))
    slots, width = len(keys[0]), len(values[0])
    if not slots or not width or any(
        len(key) != slots or len(value) != width for key, value in writes
    ):
        raise ValueError("Inconsistent matrix dimensions")
    memory = [
        [sum(key[s] * value[d] for key, value in writes) for d in range(width)]
        for s in range(slots)
    ]
    outputs = [[dot(query, column) for column in zip(*memory)] for query in queries]
    return memory, outputs


def gated_support(support, writers, readers):
    """The support of diag(writer gates) @ fixed support @ diag(reader gates)."""
    return tuple(
        tuple(w and edge and r for edge, r in zip(row, readers, strict=True))
        for row, w in zip(support, writers, strict=True)
    )


def fixed_supports(targets):
    """Enumerate all fixed two-writer, two-reader wiring masks."""
    gate_pairs = tuple(product((0, 1), repeat=2))
    for a, b, c, d in product((0, 1), repeat=4):
        support = ((a, b), (c, d))
        possible = {gated_support(support, ws, rs) for ws in gate_pairs for rs in gate_pairs}
        if all(target in possible for target in targets):
            yield support


def main():
    identity = ((1, 0), (0, 1))
    swapped = ((0, 1), (1, 0))
    values = ((2, 5), (7, 11))
    memory, ordered = read_writes(identity, values, identity)
    _, reversed_order = read_writes(identity, values, swapped)
    _, shared_slot = read_writes(((1,), (1,)), values, ((1,), (1,)))
    print(json.dumps({
        "two_slot_memory": memory,
        "token_1_readout": ordered,
        "token_2_readout": reversed_order,
        "one_shared_slot_readout": shared_slot,
        "fixed_masks_supporting_both_tokens": len(list(fixed_supports((identity, swapped)))),
        "fixed_masks_supporting_the_identity_target": len(list(fixed_supports((identity,)))),
    }, indent=2))


if __name__ == "__main__":
    main()
