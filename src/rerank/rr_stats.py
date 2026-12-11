"""Compare two reranked systems query by query (e.g. the single retriever + rerank vs the separate retrievers +
rerank, reranked in the same run with the same settings).

Inputs: two `rerank.py score` folders (ranks.parquet with qid, move, rank_first_stage and rank_reranked, in the same
query order). For every move: R@1, R@10 and MRR@10 of both systems' reranked lists, and A minus B on per-query RR@10
with a bootstrap 95% CI and a paired sign-flip permutation test (10,000 permutations, two-sided, raw p;
src/eval/significance.paired). Several pairs can be given; one random generator (numpy default_rng(0)) is used in
order: pairs in the order given, moves SPECIFY, ADDRESS, BROADEN.

usage: python src/rerank/rr_stats.py --pair NAME=A_DIR,B_DIR [--pair ...] --out DIR [--seed 0]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from src.eval.significance import metrics, paired, rr10  # noqa: E402

M = ["specify", "address", "broaden"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True, metavar="NAME=A_DIR,B_DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "results.json")):
        sys.exit("results.json exists")
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    out, L = {}, ["# Reranked systems, A minus B on per-query RR@10", "", "Raw p-values.", "",
                  "| pair | move | A first stage MRR@10 | A reranked R@1 / R@10 / MRR@10 | B reranked MRR@10 | "
                  "A minus B [95% CI] | p |", "|---|---|---|---|---|---|---|"]
    for p in a.pair:
        name, dirs = p.split("=", 1)
        adir, bdir = dirs.split(",")
        A = pd.read_parquet(os.path.join(adir, "ranks.parquet"))
        B = pd.read_parquet(os.path.join(bdir, "ranks.parquet"))
        if not (A["qid"].to_numpy() == B["qid"].to_numpy()).all():
            sys.exit(f"{name}: the two score folders are in different query orders")
        gs = []
        for d in (adir, bdir):
            with open(os.path.join(d, "rerank.json")) as f:
                gs.append(json.load(f)["generation_settings"])
        if gs[0] != gs[1]:
            sys.exit(f"{name}: the two systems were reranked with different settings")
        qmove = A["move"].to_numpy()
        res = {}
        for m in M:
            sel = qmove == m
            if not sel.any():
                continue
            r = metrics(A["rank_reranked"].to_numpy(), sel)
            f = metrics(A["rank_first_stage"].to_numpy(), sel)
            b = metrics(B["rank_reranked"].to_numpy(), sel)
            t = paired(rr10(A["rank_reranked"].to_numpy()[sel]), rr10(B["rank_reranked"].to_numpy()[sel]), rng)
            res[m] = {"a_reranked": {k: r[k] for k in ("R@1", "R@10", "MRR@10", "n")}, "a_first_stage_mrr10": f["MRR@10"],
                      "b_reranked": {k: b[k] for k in ("R@1", "R@10", "MRR@10", "n")}, "a_minus_b": t}
            L.append(f"| {name} | {m.upper()} | {f['MRR@10']:.1f} | {r['R@1']:.1f} / {r['R@10']:.1f} / {r['MRR@10']:.1f} | "
                     f"{b['MRR@10']:.1f} | {100 * t['diff']:+.2f} [{100 * t['ci'][0]:+.2f}, {100 * t['ci'][1]:+.2f}] | "
                     f"{t['p']:.4f} |")
        out[name] = {"a_dir": adir, "b_dir": bdir, "per_move": res}
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump({"seed": a.seed, "results": out}, f, indent=1, default=float)
    with open(os.path.join(a.out, "results.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
