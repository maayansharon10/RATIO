# Marker lexicons, one file per move

These files split [`data/raw/queryTerms/qt5/all_query_terms5.csv`](../raw/queryTerms/qt5/all_query_terms5.csv) into one
file per ideation move and one file for the distractor groups. They were written by `make_lexicons.py`:

```
python -I data/lexicons/make_lexicons.py data/raw/queryTerms/qt5/all_query_terms5.csv <out_dir>
```

| File | Markers | Columns | Values of the second column |
| --- | ---: | --- | --- |
| `specify.csv` | 74 | `marker`, `source` | `extendable_connective` 2, `manual` 72 |
| `address.csv` | 3,856 | `marker`, `source` | `extendable_connective` 5, `llm_generated_or_pattern_expansion` 3,773, `manual` 78 |
| `broaden.csv` | 316 | `marker`, `source` | `llm_generated` 263, `manual` 13, `pattern_expansion` 40 |
| `distractors.csv` | 1,639 | `marker`, `group` | `DENYLIST` 1,580, `common_irrelevant` 27, `explicit_contrast` 12, `explicit_similarity` 12, `implicit_similarity` 8 |

`source` follows Table 5 of the paper where the CSV allows it: `manual`; `extendable_connective` (a prefix: all its
extensions of at most five words up to a comma count as markers); `pattern_expansion`; and `llm_generated`. For
Address, the CSV does not separate LLM-generated from pattern-expansion markers, so those rows are
`llm_generated_or_pattern_expansion`.

Notes:
- Table 5 lists 3,862 Address markers, 84 of them manual. The CSV has 3,856 Address markers, 78 of them manual.
- Two markers appear both in a move file and in `DENYLIST`: "To improve upon" (Address) and "This leads to a more
  general" (Broaden).
