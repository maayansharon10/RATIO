"""Significance tests and confidence intervals for per-query retrieval metrics.

  * paired sign-flip permutation test over queries: 10,000 random sign vectors, two-sided,
    p = (1 + #{|mean of sign-flipped differences| >= |observed mean difference|}) / (10,000 + 1),
    so the smallest attainable p is 1/10,001;
  * percentile bootstrap 95% confidence intervals over queries (10,000 resamples) of a mean (e.g. MRR@10) and of a
    paired difference of means.
p-values are raw (no correction for multiple comparisons).

Metrics are computed from per-query ranks of the first gold sentence (1 = top; a rank above the cut-off, NaN or inf
means "not found"): RR@10 = 1/rank if rank <= 10 else 0, MRR@10 = mean RR@10, R@k = share of queries with rank <= k.

usage (command line):
  python src/eval/significance.py --ranks RANKS.parquet --systems A B [C ...] \
      --test A,B,address --test A,C,specify [...] --out DIR [--seed 0]
RANKS (parquet or csv) holds one row per query with columns qid, move and rank_<system> for every system.
Writes DIR/results.json and DIR/results.md: MRR@10 with a bootstrap 95% CI for every system on each move's queries,
then for every test (a, b, move) the MRR@10 difference a - b on that move's queries with its bootstrap 95% CI, the
counts of queries where a is better / worse / tied, and the raw sign-flip p. One random generator (numpy
default_rng(seed)) is used in this order: all CIs (moves address, broaden, specify; systems in the order given), then
the tests in the order given.
"""
import argparse
import json
import os

import numpy as np

N_PERM = N_BOOT = 10000
SEED, BATCH = 0, 250
MOVES = ["address", "broaden", "specify"]


def rr10(r):
    r = np.asarray(r, float)
    return np.where(r <= 10, 1.0 / r, 0.0)


def metrics(r, sel):
    """MRR@10, R@1, R@10, R@100 (%) over the queries in the boolean mask sel."""
    x = np.asarray(r, float)[sel]
    return {"MRR@10": 100 * float(rr10(x).mean()), "R@1": 100 * float(np.mean(x <= 1)),
            "R@10": 100 * float(np.mean(x <= 10)), "R@100": 100 * float(np.mean(x <= 100)), "n": int(sel.sum())}


def boot_means(x, rng, n=N_BOOT):
    """Means of n bootstrap resamples (with replacement, same size) of x."""
    x = np.asarray(x, float)
    out = np.empty(n)
    for s in range(0, n, BATCH):
        b = min(BATCH, n - s)
        out[s:s + b] = x[rng.integers(0, len(x), size=(b, len(x)))].mean(1)
    return out


def signflip_p(d, rng, n=N_PERM):
    """Two-sided paired sign-flip permutation p-value of the mean of the per-query differences d."""
    d = np.asarray(d, float)
    obs = abs(d.mean())
    hits = 0
    for s in range(0, n, BATCH):
        b = min(BATCH, n - s)
        signs = rng.choice([-1.0, 1.0], size=(b, len(d)))
        hits += int(np.sum(np.abs((signs * d).mean(1)) >= obs - 1e-12))
    return (1 + hits) / (n + 1)


def ci_mean(x, rng, n=N_BOOT):
    """Percentile bootstrap 95% CI of the mean of x."""
    b = boot_means(np.asarray(x, float), rng, n)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def paired(a, b, rng):
    """a, b: per-query values of two systems on the same queries (e.g. RR@10). Returns the difference of the means
    (a - b), its bootstrap 95% CI, the raw sign-flip p, and the numbers of queries where a is better / worse / tied."""
    d = np.asarray(a, float) - np.asarray(b, float)
    lo, hi = ci_mean(d, rng)
    return {"diff": float(d.mean()), "ci": [lo, hi], "p": float(signflip_p(d, rng, N_PERM)),
            "a_better_worse_tied": [int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())], "n": int(len(d))}


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", required=True)
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--test", action="append", default=[], metavar="A,B,MOVE")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    df = pd.read_parquet(a.ranks) if a.ranks.endswith(".parquet") else pd.read_csv(a.ranks)
    os.makedirs(a.out, exist_ok=True)
    qmove = df["move"].to_numpy()
    rr = {s: rr10(df[f"rank_{s}"].to_numpy(float)) for s in a.systems}
    rng = np.random.default_rng(a.seed)
    cis = []
    for m in MOVES:
        sel = qmove == m
        if not sel.any():
            continue
        for s in a.systems:
            lo, hi = ci_mean(rr[s][sel], rng)
            cis.append({"system": s, "queries": m, "n": int(sel.sum()), "MRR@10": 100 * float(rr[s][sel].mean()),
                        "ci_lo": 100 * lo, "ci_hi": 100 * hi})
    tests = []
    for t in a.test:
        sa, sb, m = t.split(",")
        sel = qmove == m
        r = paired(rr[sa][sel], rr[sb][sel], rng)
        tests.append({"a": sa, "b": sb, "queries": m, "MRR@10 a": 100 * float(rr[sa][sel].mean()),
                      "MRR@10 b": 100 * float(rr[sb][sel].mean()), **r})
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump({"seed": a.seed, "n_perm": N_PERM, "n_boot": N_BOOT, "ci": cis, "tests": tests}, f, indent=1)
    lines = ["# MRR@10 with 95% bootstrap CIs", "", "| system | queries | n | MRR@10 [95% CI] |", "|---|---|---|---|"]
    lines += [f"| {c['system']} | {c['queries'].upper()} | {c['n']:,} | {c['MRR@10']:.1f} [{c['ci_lo']:.1f}, {c['ci_hi']:.1f}] |"
              for c in cis]
    lines += ["", "# Paired tests (raw p, sign-flip permutation, two-sided)", "",
              "| a | b | queries | MRR@10 a | MRR@10 b | diff (a - b) [95% CI] | a better / worse / tied | p |",
              "|---|---|---|---|---|---|---|---|"]
    for t in tests:
        lines.append(f"| {t['a']} | {t['b']} | {t['queries'].upper()} (n={t['n']:,}) | {t['MRR@10 a']:.1f} | "
                     f"{t['MRR@10 b']:.1f} | {100 * t['diff']:+.2f} [{100 * t['ci'][0]:+.2f}, {100 * t['ci'][1]:+.2f}] | "
                     f"{'/'.join(map(str, t['a_better_worse_tied']))} | {t['p']:.4g} |")
    with open(os.path.join(a.out, "results.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
