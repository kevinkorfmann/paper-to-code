"""Two exact counterexamples for aggregating window medians."""
import tskit

WINDOWS = [0, 100, 200]
TIMES = [10, 100]

def build(young_spans):
    tables = tskit.TableCollection(sequence_length=200)
    tips = [tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0) for _ in range(2)]
    roots = [tables.nodes.add_row(time=t) for t in TIMES]
    for left, length in zip(WINDOWS[:-1], young_spans):
        for start, end, parent in [
            (left, left + length, roots[0]),
            (left + length, left + 100, roots[1]),
        ]:
            for child in tips:
                tables.edges.add_row(start, end, parent, child)
    tables.sort()
    return tables.tree_sequence()

def summarize(young_spans):
    ts = build(young_spans)
    counts = ts.pair_coalescence_counts(
        windows=WINDOWS, time_windows=[0, 50, 101], span_normalise=False
    )
    windows = ts.pair_coalescence_quantiles([0.5], windows=WINDOWS).ravel()
    whole = ts.pair_coalescence_quantiles([0.5]).item()
    return counts, windows, whole

def main():
    for label, y in [("more_young", (90, 40)), ("less_young", (60, 10))]:
        counts, windows, whole = summarize(y)
        print(f"{label}: young spans {counts[:, 0].astype(int).tolist()}, "
              f"window medians {windows.astype(int).tolist()}, "
              f"pooled median {whole:.0f}")

if __name__ == "__main__":
    main()
