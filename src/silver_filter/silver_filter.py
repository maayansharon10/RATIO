"""Silver filter: the LLM judge that builds the silver test sets (paper, "Silver set construction" and the appendix
with the judging prompts).

Each move has two judging prompts (config/silver_filter_prompts/):
  ADDRESS  address_p1_minimal_v2 (Minimal-v2), address_p2_ordered_v2 (Ordered-v2)
  BROADEN  broaden_p1_relaxed (Relaxed), broaden_p2_directional (Directional)
  SPECIFY  specify_p1_anchor_full_v2 (Anchor-full-v2), specify_p2_anchor_compact (Anchor-compact)
A pair is kept only if BOTH prompts of its move accept it (both_accept below).

Judge input: the string "querySentence. discourse-marker, goldSentence", i.e. the dataset's query_term_gold column
where it is present and non-empty, else query.rstrip('.') + '. ' + queryTerm.strip() + ' ' + gold (filter_input).
Request: the judging prompt in the system message, the input string in the user message. The two BROADEN prompts end
with "Input:\\n{input_string}"; that line is removed from the system message, since the input is the user message
(system_message). This has not been checked against the paper's GPT-5.4 requests.
Model call: GPT-5.4 through the OpenAI Batch API, reasoning effort medium, low verbosity, JSON output
(response_format json_object). The exact GPT-5.4 model id, and whether the paper's calls used json_object or a
JSON schema, are not recorded in the code this release was cleaned from; give the model id with --model.
Decision per prompt: ADDRESS prompts -> match_evaluation.is_match; BROADEN and SPECIFY prompts -> decision
(true/false, also accepted as the strings "True"/"False"). A reply that cannot be parsed is sent once more; if it
still cannot be parsed, it counts as a rejection (counted in the summary).

usage:
  OPENAI_API_KEY=... python src/silver_filter/silver_filter.py run --move address --pairs PAIRS.parquet \
      --model GPT_5_4_MODEL_ID --dir WORKDIR --label NAME --out DIR
  python src/silver_filter/silver_filter.py results ... (same arguments; rebuilds DIR from the downloaded files)
PAIRS.parquet: e.g. data/<move>/test.parquet of maayans/RATIO (columns querySentence, queryTerm, goldSentence and,
where present, query_term_gold). Items are identified by their row in PAIRS.parquet.
Writes DIR/decisions.parquet (one row per item and prompt), DIR/accepted.parquet (row, accept_both) and
DIR/summary.json.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from src.rerank import openai_batch as OB  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PROMPT_DIR = os.path.join(REPO, "config", "silver_filter_prompts")
PROMPTS = {"address": ["address_p1_minimal_v2", "address_p2_ordered_v2"],
           "broaden": ["broaden_p1_relaxed", "broaden_p2_directional"],
           "specify": ["specify_p1_anchor_full_v2", "specify_p2_anchor_compact"]}
EFFORT, VERBOSITY = "medium", "low"
MATCH_KEYS = ("match_evaluation", "is_match_evaluation")  # a judge model sometimes writes the second; uses are counted


def load_prompt(name):
    with open(os.path.join(PROMPT_DIR, f"{name}.txt"), "rb") as f:
        return f.read().decode()


def system_message(prompt):
    """The judging prompt without its trailing "Input:\\n{input_string}" (BROADEN prompts); the input is the user message."""
    s = prompt.rstrip()
    if s.endswith("{input_string}"):
        s = s[: -len("{input_string}")].rstrip()
        assert s.endswith("Input:"), s[-40:]
        s = s[: -len("Input:")].rstrip()
    assert "{input_string}" not in s
    return s


def filter_input(df):
    """The judge's input string, "querySentence. discourse-marker, goldSentence"."""
    built = df["querySentence"].str.rstrip(".") + ". " + df["queryTerm"].str.strip() + " " + df["goldSentence"]
    if "query_term_gold" in df.columns:
        q = df["query_term_gold"]
        return q.where(q.notna() & (q.astype(str).str.len() > 0), built)
    return built


def truth(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    raise ValueError(v)


def parse(move, text, variant=None):
    """Decision from a reply's JSON. ADDRESS: match_evaluation.is_match (also accepted under the key
    "is_match_evaluation"; uses are counted through `variant`); BROADEN and SPECIFY: decision."""
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    i, j = s.find("{"), s.rfind("}")
    d = json.loads(s[i:j + 1])
    if move != "address":
        return truth(d["decision"])
    keys = [k for k in MATCH_KEYS if k in d]
    if len(keys) != 1:
        raise KeyError(f"match keys {keys}")
    if variant is not None and keys[0] != "match_evaluation":
        variant.append(keys[0])
    return truth(d[keys[0]]["is_match"])


def parses(move, text):
    try:
        parse(move, text)
        return True
    except Exception:  # noqa: BLE001
        return False


def both_accept(decisions):
    """decisions: DataFrame with one row per (item, prompt) and a boolean `decision` column (a reply that could not be
    parsed counts as False). Returns, per item, True only if every prompt of its move accepted it."""
    return decisions.groupby("row")["decision"].all()


def run(a, offline=False):
    import pandas as pd
    if os.path.exists(os.path.join(a.out, "summary.json")):
        sys.exit(f"{a.out}/summary.json exists")
    df = pd.read_parquet(a.pairs).reset_index(drop=True)
    inputs = filter_input(df)
    prompts = {n: system_message(load_prompt(n)) for n in PROMPTS[a.move]}
    reqs = []
    for n in PROMPTS[a.move]:  # same prompt next to each other: prompt-cache friendly
        for row, inp in enumerate(inputs):
            reqs.append({"custom_id": f"{row}|{n}",
                         "body": {"model": a.model, "reasoning_effort": EFFORT, "verbosity": VERBOSITY,
                                  "response_format": {"type": "json_object"},
                                  "messages": [{"role": "system", "content": prompts[n]},
                                               {"role": "user", "content": inp}]}})
    settings = {"judge": "openai-batch", "model": a.model, "endpoint": OB.ENDPOINT, "completion_window": "24h",
                "body": {"reasoning_effort": EFFORT, "verbosity": VERBOSITY, "response_format": "json_object"},
                "move": a.move, "prompts": PROMPTS[a.move],
                "retry": "once: unparsable or finish_reason length; no-reply requests resent within an attempt, 3 rounds"}

    def ok(rec):
        return not rec["hit_limit"] and parses(a.move, rec["content"])

    res, info = OB.drive(reqs, ok=ok, settings=settings, workdir=a.dir, label=a.label, per_file=a.per_file,
                         max_active=a.max_active, poll_seconds=a.poll_seconds, max_hours=a.max_hours,
                         offline=offline, check_model=a.model)
    rows = []
    for r in reqs:
        row, n = r["custom_id"].split("|", 1)
        o = res[r["custom_id"]]
        final, var = o["final"], []
        try:
            if not o["final_ok"]:
                raise ValueError("no usable reply")
            dec, good = parse(a.move, final["content"], var), True
        except Exception:  # noqa: BLE001  no parsable answer after the retry = rejection, counted
            dec, good = False, False
        rows.append({"row": int(row), "prompt": n, "decision": bool(dec), "parse_ok": good, "key_variant": bool(var),
                     "retried": o["retried"], "no_reply": not OB.replied(final),
                     "finish_reason": (final or {}).get("finish_reason"),
                     "answer": (final or {}).get("content")})
    out = pd.DataFrame(rows)
    both = both_accept(out)
    os.makedirs(a.out, exist_ok=True)
    out.to_parquet(os.path.join(a.out, "decisions.parquet"), index=False)
    both.rename("accept_both").reset_index().to_parquet(os.path.join(a.out, "accepted.parquet"), index=False)
    summary = {"move": a.move, "pairs": a.pairs, "items": int(len(df)), "calls": len(reqs),
               "accept_both": float(both.mean()), "accepted_items": int(both.sum()),
               "accept_per_prompt": out.groupby("prompt")["decision"].mean().to_dict(),
               "parse_failures": int((~out["parse_ok"]).sum()), "retried": int(out["retried"].sum()),
               "is_match_evaluation_key_used": int(out["key_variant"].sum()), "batch": info}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k != "batch"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "results"):
        d = sub.add_parser(name)
        d.add_argument("--move", choices=sorted(PROMPTS), required=True)
        d.add_argument("--pairs", required=True)
        d.add_argument("--model", required=True, help="OpenAI model id of GPT-5.4")
        d.add_argument("--dir", required=True, help="work folder of the Batch API rounds")
        d.add_argument("--label", required=True)
        d.add_argument("--out", required=True)
        d.add_argument("--per-file", type=int, default=1500)
        d.add_argument("--max-active", type=int, default=20)
        d.add_argument("--poll-seconds", type=int, default=300)
        d.add_argument("--max-hours", type=float, default=68)
    a = ap.parse_args()
    run(a, offline=(a.cmd == "results"))


if __name__ == "__main__":
    main()
