"""Single retriever, step 3: score every checkpoint on validation and select one by mean validation MRR@10.

For each run folder of single_train.py, every checkpoint-<step> in step order and then the run folder itself (the
final model) is loaded in fp32 with max_seq_length capped at 512 (Encoder), and encodes
  * the validation pool: the 361,172 sentences of candidates/validation.parquet in row order, each as
    <document prefix> + goldSentence (the model's positive column format), and
  * the validation queries of single_data.py (their anchor column, which already holds the move's instruction prefix).
The whole pool is ranked by cosine and MRR@10 is scored per move; a hit is any pool row whose text equals the query's
gold text (nothing is excluded). The candidate with the highest unweighted mean of the three moves' MRR@10 wins; ties
go to the earliest run (in the order given), then the earliest checkpoint, the final model last. A candidate whose
weights are byte-identical to one already scored (the final model is usually the last checkpoint) gets the same
scores without being encoded again. Scores are written to <run>/val_scores.json after each candidate, and a rerun
scores only the candidates not yet scored.

usage: PYTHONPATH=$PWD python src/train/single_select.py --model modernbert|mpnet|stella --data DIR \
           --runs RUN_DIR [RUN_DIR ...] --out selection.json [--gpus 4] [--data-dir RATIO_DATA_DIR]
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from src.train import single_common as S  # noqa: E402


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def weights_hash(d):
    fs = sorted(glob.glob(os.path.join(d, "*.safetensors")) + glob.glob(os.path.join(d, "*_Dense", "*.safetensors")))
    if not fs:
        sys.exit(f"{d} has no safetensors")
    return hashlib.sha256("".join(os.path.relpath(f, d) + sha_file(f) for f in fs).encode()).hexdigest()


def candidates(run):
    cks = sorted(glob.glob(os.path.join(run, "checkpoint-*")), key=lambda x: int(x.rsplit("-", 1)[1]))
    if glob.glob(os.path.join(run, "*.safetensors")):
        cks.append(run)
    return [(os.path.basename(c) if c != run else "final", c) for c in cks]


def score_run(run, ptext, qtext, rel, moves, mcfg, cap, gpus, batch_size):
    out = os.path.join(run, "val_scores.json")
    res = S.load_json(out) if os.path.exists(out) else {"scores": {}}
    seen = {v["weights_sha256"]: k for k, v in res["scores"].items()}
    for name, d in candidates(run):
        h = weights_hash(d)
        if name in res["scores"]:
            if res["scores"][name]["weights_sha256"] != h:
                sys.exit(f"{run}/{name}: weights changed since they were scored")
            continue
        if h in seen:
            res["scores"][name] = {**{k: v for k, v in res["scores"][seen[h]].items() if k not in ("note", "minutes")},
                                   "minutes": 0.0, "note": f"same weights as {seen[h]}; not encoded again"}
        else:
            t0 = time.time()
            enc = S.Encoder(d, gpus=gpus, batch_size=batch_size, max_len=cap, trust_remote_code=mcfg["trust_remote_code"],
                            code_revision=mcfg.get("base_model_revision") if mcfg["trust_remote_code"] else None)
            try:
                E = enc.encode(ptext)
                Q = enc.encode(qtext)
            finally:
                enc.close()
            r = S.mrr10_by_move(Q, E, rel, moves)
            r["mean"] = float(np.mean([r[m] for m in S.MOVES]))
            r.update(minutes=round((time.time() - t0) / 60, 2), weights_sha256=h)
            res["scores"][name] = r
            seen[h] = name
        print(f"{run} {name}: " + json.dumps({k: res["scores"][name][k] for k in S.MOVES + ["mean"]}), flush=True)
        with open(out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(out + ".tmp", out)
    return res["scores"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["modernbert", "mpnet", "stella"], required=True)
    ap.add_argument("--data", required=True, help="output folder of single_data.py for the same --model")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--config", default=S.SINGLE_CONFIG_PATH)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    cfg = S.load_single_config(a.config)
    mcfg = cfg["models"][a.model]
    key, qcol, dcol = mcfg["repo_model_key"], mcfg["anchor_column"], mcfg["positive_column"]
    dprefix = S.doc_prefix(key)

    pool = S.read_split(S.dataset_dir(a.data_dir, cfg["dataset"]), "candidates", "validation", columns=["goldSentence"])
    if len(pool) != cfg["dataset"]["expected_val_pool_rows"]:
        sys.exit(f"validation pool has {len(pool)} rows")
    ptext = (dprefix + pool["goldSentence"]).tolist()
    by_text = {}
    for i, t in enumerate(ptext):
        by_text.setdefault(t, []).append(i)
    val = pd.read_parquet(os.path.join(a.data, "val_multi.parquet"))
    if (val[dcol] != dprefix + val["goldSentence"]).any():
        sys.exit(f"validation positives are not {dprefix!r} + goldSentence")
    rel = [np.array(by_text[g]) for g in val[dcol]]
    if any(r not in x for r, x in zip(val["row"], rel)):
        sys.exit("a validation query's own gold row is not among its relevant rows")
    moves = val["move"].to_numpy()
    qtext = val[qcol].tolist()

    cands = []
    all_scores = {}
    for ri, run in enumerate(a.runs):
        sc = score_run(run, ptext, qtext, rel, moves, mcfg, cfg["selection_max_seq_length_cap"], a.gpus, a.batch_size)
        all_scores[run] = sc
        for ni, (n, _) in enumerate(candidates(run)):
            cands.append((sc[n]["mean"], -ri, -ni, run, n))
    best = max(cands)
    sel = {"model": a.model, "selected_run": best[3], "selected": best[4],
           "selected_dir": best[3] if best[4] == "final" else os.path.join(best[3], best[4]),
           "selected_val_mrr10": all_scores[best[3]][best[4]],
           "criterion": "unweighted mean of the three moves' validation MRR@10; ties: earliest run, then earliest "
                        "checkpoint, the final model last",
           "val_queries": {m: int((moves == m).sum()) for m in S.MOVES}, "all": all_scores}
    with open(a.out, "w") as f:
        json.dump(sel, f, indent=1)
    print(json.dumps({k: sel[k] for k in ("selected_run", "selected", "selected_dir", "selected_val_mrr10")}, indent=1))


if __name__ == "__main__":
    main()
