"""Write one clean marker file per move from the released lexicon CSV.

Usage: python -I make_lexicons.py <all_query_terms5.csv> <out_dir>

Reads the CSV only. Writes <out_dir>/{specify,address,broaden}.csv with columns
marker,source and <out_dir>/distractors.csv with columns marker,group.
Refuses to overwrite existing files. Prints row counts per move and source.

Source labels follow Table 5 of the paper where the CSV allows it:
  manual       -> manual
  special_word -> extendable_connective (a prefix; all its extensions of at most
                  five words up to a comma count as markers)
  combo        -> pattern_expansion
  LLMgenerated -> llm_generated for Broaden; for Address the CSV does not
                  separate LLM-generated from pattern-expansion markers, so
                  those rows get llm_generated_or_pattern_expansion.
"""
import collections
import csv
import os
import sys

MOVES = {
    "more_specific": "specify",
    "Solving_problems_improvements_mitigation": "address",
    "more_generally": "broaden",
}
DISTRACTORS = {"DENYLIST", "common_irrelevant", "explicit_contrast",
               "explicit_similarity", "implicit_similarity"}


def source_label(move, query_type):
    if query_type == "manual":
        return "manual"
    if query_type == "special_word":
        return "extendable_connective"
    if query_type == "combo":
        return "pattern_expansion"
    if query_type == "LLMgenerated":
        return "llm_generated" if move == "broaden" else "llm_generated_or_pattern_expansion"
    raise ValueError(f"unknown query_type {query_type!r} for move {move}")


def main(src, out_dir):
    with open(src, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    per_move = collections.defaultdict(list)
    distractors = []
    for r in rows:
        g = r["group"]
        if g in MOVES:
            move = MOVES[g]
            per_move[move].append((r["word"], source_label(move, r["query_type"])))
        elif g in DISTRACTORS:
            distractors.append((r["word"], g))
        else:
            raise ValueError(f"unknown group {g!r}")
    targets = [os.path.join(out_dir, f"{m}.csv") for m in ("specify", "address", "broaden")]
    targets.append(os.path.join(out_dir, "distractors.csv"))
    for t in targets:
        if os.path.exists(t):
            raise SystemExit(f"refusing to overwrite {t}")
    os.makedirs(out_dir, exist_ok=True)
    for move in ("specify", "address", "broaden"):
        with open(os.path.join(out_dir, f"{move}.csv"), "x", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["marker", "source"])
            w.writerows(per_move[move])
        c = collections.Counter(s for _, s in per_move[move])
        print(move, len(per_move[move]), dict(sorted(c.items())))
    with open(os.path.join(out_dir, "distractors.csv"), "x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["marker", "group"])
        w.writerows(distractors)
    print("distractors", len(distractors), dict(sorted(collections.Counter(g for _, g in distractors).items())))
    print("total rows read", len(rows))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
