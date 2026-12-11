"""Single retriever, step 1: training pairs of all three moves and validation queries, with one model's prefixes.

Training pairs (the per-move `train` splits of maayans/RATIO):
  ADDRESS  all 195,605 pairs
  BROADEN  the 13,687 pairs upsampled to the size of ADDRESS: every pair 14 times (191,618) plus 3,987 pairs drawn
           once more without replacement (seed 0), so 9,700 pairs appear 14 times and 3,987 pairs 15 times
  SPECIFY  all 2,605,515 pairs
  -> 2,996,725 pairs. Their order is left to the trainer's shuffling sampler (NO_DUPLICATES batches, so repeated
     BROADEN pairs never share a batch).
Each query carries its move's instruction (config/move_instructions.json) inside the model's query prefix:
  modernbert  anchor   = "search_query: Instruct: <instruction>\\nQuery: " + query  (querySentence_prompt_search_query)
              positive = "search_document: " + gold                                  (goldSentence_prompt_search_query)
  mpnet       anchor   = "query: Instruct: <instruction>\\nQuery: " + query          (querySentence_prompt)
              positive = "document: " + gold                                         (goldSentence_prompt)
  stella      anchor   = "Instruct: <instruction>\\nQuery: " + query                 (querySentence_group_s2p_query)
              positive = "document: " + gold                                         (goldSentence_prompt)
The column names are the ones each model's setup in config/models/configModel_cs2_qt5.json maps to anchor/positive.
Validation (for checkpoint selection by mean validation MRR@10 over the moves, single_select.py): the per-move
`validation` splits (ADDRESS 13,082, BROADEN 495, SPECIFY 10,000 drawn from 79,583 with seed 0 to bound the evaluation
time), each query with its own move's instruction, each pair mapped to its own row of candidates/validation.parquet
by (query, gold), which is also its gold sentence's row in the validation pool.
The random draws use one generator (numpy default_rng(0)) in this order: the extra BROADEN copies, a SPECIFY draw that
is not used (kept so that the validation sample is the one of the released runs), the SPECIFY validation sample.

usage: python src/train/single_data.py --model modernbert|mpnet|stella --out DIR [--data-dir RATIO_DATA_DIR]
Writes DIR/train_multi.parquet, DIR/val_multi.parquet, DIR/data_info.json (counts, prefixes, and the number of
training sentences that also occur in the test pool or among the silver queries).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from src.train import single_common as S  # noqa: E402


def frame(df, m, rows, key, qcol, dcol):
    return pd.DataFrame({"move": m, "corpusid": df["corpusid"].values, "queryTerm_group": df["queryTerm_group"].values,
                         "querySentence": df["querySentence"].values, "goldSentence": df["goldSentence"].values,
                         qcol: (S.query_prefix(key, m) + df["querySentence"]).values,
                         dcol: (S.doc_prefix(key) + df["goldSentence"]).values,
                         "row": rows})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["modernbert", "mpnet", "stella"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default=None,
                    help="folder with <config>/<split>.parquet of maayans/RATIO; default: download the pinned revision")
    ap.add_argument("--config", default=S.SINGLE_CONFIG_PATH)
    a = ap.parse_args()
    cfg = S.load_single_config(a.config)
    dcfg, mcfg = cfg["dataset"], cfg["models"][a.model]
    key, qcol, dcol = mcfg["repo_model_key"], mcfg["anchor_column"], mcfg["positive_column"]
    repo_cfg = S.load_json(os.path.join(S.REPO, "config", "models", "configModel_cs2_qt5.json"))
    if repo_cfg["models"][key][mcfg["repo_query_setup"]]["columns_setup_dict"] != {qcol: "anchor", dcol: "positive"}:
        sys.exit(f"configModel_cs2_qt5.json maps other columns for {key}/{mcfg['repo_query_setup']}")
    data = S.dataset_dir(a.data_dir, dcfg)
    os.makedirs(a.out, exist_ok=False)
    rng = np.random.default_rng(dcfg["seed"])

    tr = {m: S.read_split(data, m, "train") for m in S.MOVES}
    n = len(tr["address"])
    nb = len(tr["broaden"])
    take = {"address": np.arange(n),
            "broaden": np.concatenate([np.tile(np.arange(nb), n // nb),
                                       np.sort(rng.choice(nb, n - (n // nb) * nb, replace=False))])}
    rng.choice(len(tr["specify"]), n, replace=False)  # not used; keeps the generator state of the released runs
    take["specify"] = np.arange(len(tr["specify"]))
    train = pd.concat([frame(tr[m].iloc[take[m]], m, take[m], key, qcol, dcol) for m in S.MOVES], ignore_index=True)
    info = {"model": a.model, "repo_model_key": key, "repo_query_setup": mcfg["repo_query_setup"],
            "columns": {qcol: "anchor", dcol: "positive"},
            "train_pairs": {m: int(len(take[m])) for m in S.MOVES},
            "source_pairs": {m: int(len(tr[m])) for m in S.MOVES},
            "broaden_copies": {"14x": int(nb - (n - (n // nb) * nb)), "15x": int(n - (n // nb) * nb)},
            "query_prefix": {m: S.query_prefix(key, m) for m in S.MOVES}, "doc_prefix": S.doc_prefix(key),
            "dataset": {"repo_id": dcfg["repo_id"], "revision": dcfg["revision"]}}
    del tr

    # Overlap count, recorded and not a stop: training query and gold sentences (counted per training pair, so
    # repeated BROADEN pairs count each time) whose text also occurs in the test pool (candidates/test) or among the
    # silver queries. Appendix E.1 of the paper reports 331 for the released runs.
    test_text = set(S.read_split(data, "candidates", "test", columns=["goldSentence"])["goldSentence"])
    for m in S.MOVES:
        test_text |= set(S.read_split(data, m, "silver", columns=["querySentence"])["querySentence"])
    info["train_sentences_in_test_pool_or_silver"] = int(train["querySentence"].isin(test_text).sum()
                                                         + train["goldSentence"].isin(test_text).sum())
    del test_text

    vals = []
    for m in S.MOVES:
        va = S.read_split(data, m, "validation")
        rows = S.val_rows(data, va)
        info.setdefault("val_pairs_found_in_candidates", {})[m] = [int((rows >= 0).sum()), len(va)]
        va, rows = va[rows >= 0], rows[rows >= 0]
        if m == "specify":
            keep = np.sort(rng.choice(len(va), dcfg["n_val_specify"], replace=False))
            va, rows = va.iloc[keep], rows[keep]
        vals.append(frame(va, m, rows, key, qcol, dcol))
    val = pd.concat(vals, ignore_index=True)
    info["val_queries"] = {m: int((val["move"] == m).sum()) for m in S.MOVES}

    problems = []
    for k in ("train_pairs", "source_pairs", "val_queries"):
        if info[k] != dcfg[f"expected_{k}"]:
            problems.append(f"{k} {info[k]} != expected {dcfg[f'expected_{k}']}")
    if info["broaden_copies"] != dcfg["expected_broaden_copies"]:
        problems.append(f"broaden_copies {info['broaden_copies']} != expected {dcfg['expected_broaden_copies']}")
    if problems:
        sys.exit("counts differ from the released runs: " + "; ".join(problems))

    train.to_parquet(os.path.join(a.out, "train_multi.parquet"), index=False)
    val.to_parquet(os.path.join(a.out, "val_multi.parquet"), index=False)
    with open(os.path.join(a.out, "data_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    print(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
