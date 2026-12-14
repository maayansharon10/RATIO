#!/usr/bin/env python3
"""
add_silver_to_info_table.py — add the silver test sets to step 2's datasets_info_table.

For each relation group, keeps the rows of PAIRS (the file given to silver_filter.py --pairs) that both
judging prompts accepted (ACCEPTED: the accepted.parquet written by silver_filter.py), saves them next to
PAIRS as <PAIRS name>__silver.parquet.gz, and adds two columns to the info table, joined on groupName:
    test_queries_silver_path, test_queries_silver_len
Groups not given (e.g. `all`) get no silver path, and 4_evaluate_trained_on_test.py --split silver skips them.

PAIRS should be the group's test queries file from step 2 (test_queries_gold_path), or a sample of its rows,
so the silver file keeps the columns that the model config's setup_column_dict reads.

Usage:
    python src/eval/add_silver_to_info_table.py --dataset-info-table INFO.parquet.gz \
        --group Solving_problems_improvements_mitigation PAIRS ACCEPTED \
        --group more_generally PAIRS ACCEPTED \
        --group more_specific PAIRS ACCEPTED

Writes <INFO name>__with_silver.parquet.gz next to INFO (or --out). Existing files are not overwritten.
"""

import argparse
import os

import pandas as pd


def strip_suffix(path):
    name = os.path.basename(path)
    for suffix in (".gz", ".parquet"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def write_silver(pairs_path, accepted_path):
    # silver_filter.py numbers the items by their row in PAIRS after reset_index
    pairs = pd.read_parquet(pairs_path).reset_index(drop=True)
    accepted = pd.read_parquet(accepted_path)
    if len(accepted) != len(pairs) or accepted["row"].max() >= len(pairs):
        raise ValueError(f"{accepted_path} has {len(accepted)} items but {pairs_path} has {len(pairs)} rows; "
                         f"was it built from this file?")
    keep = accepted.loc[accepted["accept_both"].astype(bool), "row"].sort_values().to_numpy()
    silver = pairs.iloc[keep].reset_index(drop=True)

    out = os.path.join(os.path.dirname(pairs_path), f"{strip_suffix(pairs_path)}__silver.parquet.gz")
    if os.path.exists(out):
        raise FileExistsError(out)
    silver.to_parquet(out, index=False, compression="gzip")
    print(f"{pairs_path}: kept {len(silver):,} of {len(pairs):,} rows -> {out}", flush=True)
    return out, len(silver)


def main(args):
    info = pd.read_parquet(args.dataset_info_table)
    if "test_queries_silver_path" in info.columns:
        raise ValueError(f"{args.dataset_info_table} already has test_queries_silver_path")
    groups = [g for g, _, _ in args.group]
    unknown = sorted(set(groups) - set(info["groupName"]))
    if unknown or len(groups) != len(set(groups)):
        raise ValueError(f"unknown or repeated groups: {unknown or groups}; "
                         f"the info table has {sorted(info['groupName'].unique())}")

    out = args.out or os.path.join(os.path.dirname(args.dataset_info_table),
                                   f"{strip_suffix(args.dataset_info_table)}__with_silver.parquet.gz")
    if os.path.exists(out):
        raise FileExistsError(out)

    rows = []
    for group, pairs_path, accepted_path in args.group:
        path, n = write_silver(pairs_path, accepted_path)
        rows.append({"groupName": group, "test_queries_silver_path": path, "test_queries_silver_len": n})

    merged = info.merge(pd.DataFrame(rows), on="groupName", how="left")
    merged["test_queries_silver_len"] = merged["test_queries_silver_len"].astype("Int64")
    merged.to_parquet(out, index=False, compression="gzip")
    print(f"wrote {out}: {int(merged['test_queries_silver_path'].notna().sum())} of {len(merged)} rows "
          f"have a silver path", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-info-table', required=True,
                        help='the datasets_info_table parquet written by step 2')
    parser.add_argument('--group', nargs=3, action='append', required=True,
                        metavar=('GROUP', 'PAIRS', 'ACCEPTED'),
                        help="a groupName of the info table, the pairs file given to silver_filter.py, "
                             "and its accepted.parquet; repeat for each group")
    parser.add_argument('--out', default=None,
                        help='output path (default: <info table name>__with_silver.parquet.gz next to it)')
    main(parser.parse_args())
