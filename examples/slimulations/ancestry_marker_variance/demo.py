"""One-generation two-marker ancestry variation under recombination."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
N = 20000
RATES = (0.0, 0.25, 0.5)
SEEDS = (20261225, 20261226, 20261227)


def exact_distribution(r):
    # Number of source-A markers in a gamete: 0, 1, 2.
    g = ((1-r)/2, r, (1-r)/2)
    return [sum(g[i]*g[k-i] for i in range(3) if 0 <= k-i < 3)
            for k in range(5)]


def stats(p):
    mean = sum(k / 4 * x for k,x in enumerate(p))
    var = sum((k / 4 - mean)**2 * x for k,x in enumerate(p))
    return mean, var, p[0]+p[4]


def run(slim):
    rows = []
    for r,seed in zip(RATES,SEEDS,strict=True):
        result = subprocess.run([slim,"-s",str(seed),"-d",f"N={N}","-d",f"RATE={r}",
                                 str(HERE/"model.slim")],capture_output=True,text=True,check=True)
        lines = result.stdout.splitlines()
        counts = [int(x) for x in next(l for l in lines if l.startswith("COUNTS ")).split()[1:]]
        marginals = [int(x) for x in next(l for l in lines if l.startswith("MARGINALS ")).split()[1:]]
        if len(counts)!=5 or sum(counts)!=N or min(counts)<0 or len(marginals)!=2 or sum(marginals)!=sum(k*c for k,c in enumerate(counts)):
            raise ValueError("Invalid cohort output")
        obs=stats([c/N for c in counts])
        exp=stats(exact_distribution(r))
        rows.append({"r":r,"seed":seed,"counts":counts,
                     "marginal_frequencies":[x/(2*N) for x in marginals],
                     "mean":round(obs[0],6),"variance":round(obs[1],6),"extreme_fraction":round(obs[2],6),
                     "expected_mean":round(exp[0],6),"expected_variance":round(exp[1],6),
                     "expected_extreme_fraction":round(exp[2],6)})
    return {"diploid_offspring_per_arm":N,"rows":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slim",default=os.environ.get("SLIM_BIN","slim"))
    parser.add_argument("--check-sample",action="store_true")
    args=parser.parse_args()
    output=json.dumps(run(args.slim),indent=2,sort_keys=True)+"\n"
    if args.check_sample:
        if output!=(HERE/"sample_output.json").read_text():
            raise SystemExit("Replay differs from checked sample")
    else:
        print(output,end="")
