"""One-request restore planning with a linear prefix and synthetic costs."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Plan:
    position: int
    load: int
    replay: int

    @property
    def total(self):
        return self.load + self.replay


def choose(kv_load, checkpoint_load, replay):
    """None marks a missing KV block. All costs use the same arbitrary unit."""
    best = Plan(0, 0, replay[0])
    prefix_load = 0
    for p, cost in enumerate(kv_load, 1):
        if cost is None:
            break
        prefix_load += cost
        if p in checkpoint_load:
            candidate = Plan(p, prefix_load + checkpoint_load[p], replay[p])
            if candidate.total < best.total:
                best = candidate
    return best


def main():
    checkpoints = {2: 0, 4: 6}
    replay = (12, 9, 6, 3, 0)
    for label, kv in [
        ("deep blocks on host", (0, 0, 4, 4)),
        ("deep blocks on accelerator", (0, 0, 0, 0)),
        ("deep blocks and state on accelerator", (0, 0, 0, 0)),
        ("early KV gap", (0, None, 0, 0)),
    ]:
        states = {2: 0, 4: 0} if label == "deep blocks and state on accelerator" else checkpoints
        plan = choose(kv, states, replay)
        print(f"{label}: restore={plan.position}, load={plan.load}, "
              f"replay={plan.replay}, total={plan.total}")


if __name__ == "__main__":
    main()
