"""Listwise LLM reranking of first-stage top-100 lists with GPT-5-mini (paper: "+ rerank" rows; prompt in the appendix
"Reranker").

Protocol
  sent        only queries whose gold sentence is in the first-stage top 100; the others keep their first-stage
              ranking (their top-10 metrics cannot change).
  system msg  SYSTEM_TEMPLATE with {move} = ADDRESS / BROADEN / SPECIFY and {relation} = the move's RELATION line.
  user msg    "Query: <query>", a blank line, then one line per candidate "[i] <text>", i = 1..100 in first-stage
              order; raw query and candidate text, no prefix or instruction.
  request     /v1/chat/completions through the Batch API: model gpt-5-mini-2025-08-07, reasoning_effort "medium";
              no response_format, max_completion_tokens, temperature or seed.
              OpenAI shut down gpt-5-mini-2025-08-07 on December 11, 2026, after the paper's runs. To run the script,
              pass a model that is still served with --model; its results will differ from the paper's.
  output      JSON {"ranking": [...]}: the final list is the valid, unique indices (1..N, at most 10, in the model's
              order), then the remaining candidates in first-stage order. A reply without a parsable ranking, or one
              stopped at the token limit, is sent once more; if that fails too, the query keeps its first-stage order.
              A ranking with fewer than 10 valid unique indices is filled in first-stage order. Counts of each case
              are reported.

Input: a first-stage LISTS file (JSONL), one line per query:
  {"qid": "...", "move": "address|broaden|specify", "query": "<query sentence>",
   "cand_text": ["<candidate 1>", ..., "<candidate 100>"],     first-stage top 100, best first
   "gold_pos": [3],                                             1-based positions of the gold sentence(s) in cand_text
                                                                (the gold and exact text copies of it); [] if none
   "rank_first_stage": 3,                                       first-stage rank of the first gold; null = not found
   "own_in_list": false}                                        optional: the query's own sentence is candidate 1
Note: the code that builds these lists in the paper's setting (silver queries against the 404,371-sentence test
pool, where the query's own sentence stays in the pool and counts as a wrong hit) is not part of this release.

usage:
  OPENAI_API_KEY=... python src/rerank/rerank.py run   --lists LISTS.jsonl --dir WORKDIR --label NAME --out results.jsonl \
      [--model MODEL_ID]
  python src/rerank/rerank.py results --lists LISTS.jsonl --dir WORKDIR --label NAME --out results.jsonl   (offline)
  python src/rerank/rerank.py score --lists LISTS.jsonl --results results.jsonl --out DIR
`run` is resumable (run the same command again). `score` writes DIR/ranks.parquet (qid, move, rank_first_stage,
rank_reranked) and DIR/rerank.json (R@1, R@10, MRR@10 per move before and after reranking, and the counts).
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from src.rerank import openai_batch as OB  # noqa: E402

MOVES = ["address", "broaden", "specify"]
SYSTEM_TEMPLATE = (
    "You rerank candidate sentences taken from computer-science papers for one query sentence.\n"
    "Target relation (\"{move}\"): {relation}\n"
    "\n"
    "Rules:\n"
    "- Judge each candidate only by how well it stands in the target relation to the query. Topical similarity alone "
    "is not enough; a candidate that merely restates the query does not satisfy the relation.\n"
    "- The candidates are numbered [1]..[N]. Their order carries no information about relevance.\n"
    "- Return the indices of the 10 candidates that best satisfy the relation, best first. Use only indices that "
    "appear in the list, no duplicates.\n"
    "- Output JSON only: {{\"ranking\": [<index>, ...]}}")
RELATION = {
    "address": "the candidate proposes, describes or evaluates a solution, improvement or mitigation for the problem, "
               "limitation or need stated in the query.",
    "broaden": "the candidate states the query's research problem, idea or method in a MORE GENERAL form: the query is a "
               "specific instance or special case of what the candidate describes.",
    "specify": "the candidate states a MORE SPECIFIC instance, special case or concrete realisation of the research "
               "problem, idea or method described in the query.",
}
MODEL = "gpt-5-mini-2025-08-07"  # the paper's reranker; shut down by OpenAI on December 11, 2026
EFFORT = "medium"
SETTINGS = {"reranker": "openai-batch", "model": MODEL, "endpoint": OB.ENDPOINT, "completion_window": "24h",
            "body": {"reasoning_effort": EFFORT},
            "retry": "once: unparsable or finish_reason length; no-reply requests resent within an attempt, 3 rounds"}


def system_message(move):
    return SYSTEM_TEMPLATE.format(move=move.upper(), relation=RELATION[move])


def user_message(query, cands):
    return "Query: " + query + "\n\n" + "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(cands))


def body(r, model=MODEL):
    return {"model": model, "reasoning_effort": EFFORT,
            "messages": [{"role": "system", "content": system_message(r["move"])},
                         {"role": "user", "content": user_message(r["query"], r["cand_text"])}]}


def parse(text):
    """The last JSON object {"ranking": [...]} in the reply -> list of ints, or None."""
    m = None
    for m in re.finditer(r"\{[^{}]*\"ranking\"\s*:\s*\[[^\]]*\][^{}]*\}", text):
        pass
    if m is None:
        return None
    try:
        r = json.loads(m.group(0))["ranking"]
    except (ValueError, KeyError, TypeError):
        return None
    if not isinstance(r, list):
        return None
    out = []
    for x in r:
        if isinstance(x, bool):
            return None
        if isinstance(x, (int, float)) and float(x).is_integer():
            out.append(int(x))
        elif isinstance(x, str) and x.strip().strip("[]").isdigit():
            out.append(int(x.strip().strip("[]")))
        else:
            return None
    return out


def ranking_of(rec):
    """Usable ranking of a reply record, or None (no reply, token limit, or nothing parsable)."""
    if not OB.replied(rec) or rec["hit_limit"]:
        return None
    return parse(rec["content"].rsplit("</think>", 1)[-1])  # text after a closing thinking tag, if any


def final_list(n, ranking):
    """Indices 1..n: the valid unique reranked ones (at most 10), then the rest in first-stage order. Also returns the
    number of valid unique indices used and whether the reply had any out-of-range or repeated index."""
    top, seen, bad = [], set(), False
    for x in ranking or []:
        if not 1 <= x <= n or x in seen:
            bad = True
            continue
        seen.add(x)
        if len(top) < 10:
            top.append(x)
    used = set(top)
    return top + [i for i in range(1, n + 1) if i not in used], len(top), bad


def read_lists(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for x in f:
            if x.strip():
                rows.append(json.loads(x))
    qids = [r["qid"] for r in rows]
    if len(set(qids)) != len(qids):
        sys.exit(f"{path}: a qid appears twice")
    for r in rows:
        if r["move"] not in MOVES:
            sys.exit(f"{r['qid']}: unknown move {r['move']}")
        if r["gold_pos"] and r.get("rank_first_stage") != min(r["gold_pos"]):
            sys.exit(f"{r['qid']}: first gold at {min(r['gold_pos'])}, rank_first_stage {r.get('rank_first_stage')}")
    return rows


def to_send(rows):
    return [r for r in rows if r["gold_pos"]]


def run(a, offline=False):
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    rows = to_send(read_lists(a.lists))
    print(f"{len(rows)} queries have the gold in the first-stage list and are sent", flush=True)
    reqs = [{"custom_id": r["qid"], "body": body(r, a.model)} for r in rows]
    res, info = OB.drive(reqs, ok=lambda rec: ranking_of(rec) is not None, settings=dict(SETTINGS, model=a.model),
                         workdir=a.dir, label=a.label, per_file=a.per_file, max_active=a.max_active,
                         poll_seconds=a.poll_seconds, max_hours=a.max_hours, offline=offline, check_model=a.model)
    with open(a.out + ".tmp", "w") as f:
        for r in rows:
            o = res[r["qid"]]
            first, final = o["first"], o["final"]
            f.write(json.dumps({"qid": r["qid"], "move": r["move"], "ranking": ranking_of(final),
                                "retried": o["retried"], "first_parsed": o["first_ok"],
                                "first_hit_limit": bool(first and first["hit_limit"]),
                                "hit_limit": bool(final and final["hit_limit"]), "no_reply": not OB.replied(final),
                                "new_tokens": final["usage"]["completion_tokens"] if OB.replied(final) else 0,
                                "attempts": [first, final] if o["retried"] else [first]}) + "\n")
    os.replace(a.out + ".tmp", a.out)
    with open(a.out + ".info.json", "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({k: info[k] for k in ("n_requests", "rounds", "retried", "no_reply_after_attempt1_rounds",
                                           "no_reply_after_retry", "usage")}, indent=1), flush=True)


def score(a):
    import pandas as pd
    from src.eval.significance import metrics
    rows = read_lists(a.lists)
    res = {}
    with open(a.results) as f:
        for x in f:
            r = json.loads(x)
            if r["qid"] in res:
                sys.exit(f"{r['qid']} has two results")
            res[r["qid"]] = r
    sent = to_send(rows)
    missing = {r["qid"] for r in sent} - set(res)
    if missing:
        sys.exit(f"{len(missing)} sent queries have no result, e.g. {sorted(missing)[:3]}")
    rk = np.array([np.inf if r.get("rank_first_stage") is None else float(r["rank_first_stage"]) for r in rows])
    new = rk.copy()
    counts = {m: {"sent": 0, "unparsed_after_retry": 0, "retried": 0, "fewer_than_10_valid": 0,
                  "invalid_or_repeated_index": 0, "hit_limit": 0, "own_sentence_in_reranked_top10": 0} for m in MOVES}
    for i, r in enumerate(rows):
        if not r["gold_pos"]:
            continue
        c = counts[r["move"]]
        c["sent"] += 1
        out = res[r["qid"]]
        c["retried"] += int(out["retried"])
        c["hit_limit"] += int(out["hit_limit"])
        if out["ranking"] is None:
            c["unparsed_after_retry"] += 1
            continue  # keeps its first-stage order
        lst, nvalid, bad = final_list(len(r["cand_text"]), out["ranking"])
        c["fewer_than_10_valid"] += int(nvalid < 10)
        c["invalid_or_repeated_index"] += int(bad)
        if r.get("own_in_list") and 1 in lst[:10]:
            c["own_sentence_in_reranked_top10"] += 1
        gp = set(r["gold_pos"])
        new[i] = next(j + 1 for j, x in enumerate(lst) if x in gp)
    os.makedirs(a.out, exist_ok=True)
    qmove = np.array([r["move"] for r in rows])
    keep = ("MRR@10", "R@1", "R@10", "n")
    present = [m for m in MOVES if (qmove == m).any()]
    met = {m: {k: v for k, v in metrics(new, qmove == m).items() if k in keep} for m in present}
    first = {m: {k: v for k, v in metrics(rk, qmove == m).items() if k in keep} for m in present}
    pd.DataFrame({"qid": [r["qid"] for r in rows], "move": qmove, "rank_first_stage": rk,
                  "rank_reranked": new}).to_parquet(os.path.join(a.out, "ranks.parquet"), index=False)
    info_path = a.results + ".info.json"
    settings = None
    if os.path.exists(info_path):
        with open(info_path) as f:
            settings = json.load(f)["settings"]
    with open(os.path.join(a.out, "rerank.json"), "w") as f:
        json.dump({"generation_settings": settings, "reranked": met, "first_stage": first, "counts": counts}, f, indent=1)
    print(json.dumps({"reranked": met, "first_stage": first, "counts": counts}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "results"):
        d = sub.add_parser(name)
        d.add_argument("--lists", required=True)
        d.add_argument("--dir", required=True, help="work folder of the Batch API rounds")
        d.add_argument("--label", required=True, help="name of this run, stored in the batches' metadata")
        d.add_argument("--out", required=True)
        d.add_argument("--per-file", type=int, default=1500)
        d.add_argument("--max-active", type=int, default=20)
        d.add_argument("--poll-seconds", type=int, default=300)
        d.add_argument("--max-hours", type=float, default=68)
        d.add_argument("--model", default=MODEL,
                       help=f"OpenAI model id (default: the paper's {MODEL}, shut down on December 11, 2026)")
    s = sub.add_parser("score")
    s.add_argument("--lists", required=True)
    s.add_argument("--results", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "results":
        run(a, offline=True)
    else:
        score(a)


if __name__ == "__main__":
    main()
