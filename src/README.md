# RATIO: additional experiment code

This page describes the code for these experiments in the RATIO paper:

| part | folder | paper |
|---|---|---|
| single retriever for all three moves (data, training, checkpoint selection) | `src/train/single_*.py` | Appendix "more retrievers" |
| GPT-5-mini listwise reranking of first-stage top-100 lists | `src/rerank/rerank.py`, `src/rerank/openai_batch.py` | "+ rerank" rows, Appendix "Reranker" |
| comparison of two reranked systems, query by query | `src/rerank/rr_stats.py` | Appendix "more retrievers", Reranking |
| bootstrap CIs and paired sign-flip tests | `src/eval/significance.py` | used by the above |
| LLM silver filter (two judging prompts per move) | `src/silver_filter/silver_filter.py`, `config/silver_filter_prompts/` | "Silver set construction", judge appendix |

## Layout and setup

The files sit in the repository root, next to the existing files:

```
config/models/configModel_cs2_qt5.json     (existing)
config/move_instructions.json              (this release)
config/single_retriever.json               (this release)
config/silver_filter_prompts/*.txt         (this release)
src/train/3_train_models_hpo_ddp.py        (existing; imported, not modified)
src/train/single_{common,data,train,select}.py
src/rerank/{rerank,openai_batch,rr_stats}.py
src/eval/significance.py
src/silver_filter/silver_filter.py
```

Run all commands from the repository root. The scripts add the root to `sys.path` themselves, and the
training scripts also need `PYTHONPATH=$PWD`.

### Requirements

Versions used for the released runs are pinned below. Other packages were not pinned.

| package | version | used by |
|---|---|---|
| python | 3 | all |
| torch | 2.6.0+cu124 | train, select |
| sentence-transformers | 5.4.0 | train, select |
| transformers | 4.48.2 | train, select |
| accelerate | 1.4.0 | train |
| datasets | (not pinned) | train |
| wandb | (not pinned; imported by `3_train_models_hpo_ddp.py`) | train |
| huggingface_hub | (not pinned) | data download |
| numpy, pandas, pyarrow | (not pinned) | all |
| openai | 1.x (no tested version; see below) | rerank, silver filter |

* `single_train.py` records the versions in `train_run.json` but does not enforce them. The training
  script's DDP workarounds are specific to these versions (see its docstring and
  `requirements-train.txt`).
* The released runs used 4 NVIDIA L40S GPUs.
* No `openai` package version is recorded for the paper's runs, so none is given here. The internal
  driver behind the GPT-5-mini reranking called the OpenAI Batch REST API directly, without the
  package. These scripts use the official `openai` Python client instead, through calls that exist
  throughout its 1.x versions (`files.create`, `files.content`, `files.delete`, `batches.create`,
  `batches.retrieve`, `batches.list`, `models.retrieve`). They have not been run with any particular
  version.

### Data

All inputs come from the Hugging Face dataset [`maayans/RATIO`](https://huggingface.co/datasets/maayans/RATIO),
revision `7fcd22bf33b41ab6ff7b04b656a94b31421a8a45` (pinned in `config/single_retriever.json`). The
dataset folder `data/` holds `<config>/<split>.parquet`:

* configs `address`, `broaden`, `specify`: splits `train`, `validation`, `test`, `silver`
* config `candidates`: splits `train`, `validation`, `test`

Columns read by this code:

| script | file(s) | columns |
|---|---|---|
| `single_data.py` | `<move>/train`, `<move>/validation` | `corpusid`, `queryTerm_group`, `querySentence`, `goldSentence` |
| `single_data.py`, `single_select.py` | `candidates/validation` | `querySentence`, `goldSentence` (data), `goldSentence` (select) |
| `silver_filter.py` | e.g. `<move>/test` | `querySentence`, `queryTerm`, `goldSentence`, and `query_term_gold` where present |

Without `--data-dir`, `single_data.py` and `single_select.py` download the pinned revision with
`huggingface_hub.snapshot_download`. With `--data-dir`, they use a local folder that holds
`<config>/<split>.parquet`.

---

## 1. Single retriever for all three moves

One retriever is trained on the pairs of all three moves. Each query carries its move's instruction
(`config/move_instructions.json`) inside the model's query prefix:

| `--model` | base model (revision) | query text | document text | max_seq_length |
|---|---|---|---|---|
| `modernbert` | `lightonai/modernbert-embed-large` (95a19bf) | `search_query: Instruct: <instruction>\nQuery: <query>` | `search_document: <sentence>` | 512 |
| `mpnet` | `sentence-transformers/all-mpnet-base-v2` (e8c3b32) | `query: Instruct: <instruction>\nQuery: <query>` | `document: <sentence>` | 384 |
| `stella` | `NovaSearch/stella_en_1.5B_v5` (7817065, `trust_remote_code`) | `Instruct: <instruction>\nQuery: <query>` | `document: <sentence>` | 1024 |

### The three released configurations (`config/single_retriever.json`)

All three use:
* 1 epoch over 2,996,725 pairs: ADDRESS all 195,605; BROADEN's 13,687 pairs upsampled to 195,605;
  SPECIFY all 2,605,515.
* 4 GPUs, `MultipleNegativesRankingLoss` gathered across GPUs, NO_DUPLICATES batches.
* bf16, linear schedule, warmup ratio 0.1, trainer seed 42.
* A checkpoint every 1/8 epoch, selected by the mean validation MRR@10 over the three moves.

| model | per-GPU batch (in-batch candidates) | lr | weight decay | max grad norm | released checkpoint | mean val MRR@10 |
|---|---|---|---|---|---|---|
| ModernBERT-embed-large | 24 (96) | 3e-5 | 0 | 1.0 | `checkpoint-31208` | 35.07 |
| all-mpnet-base-v2 | 64 (256) | 3e-5 | 0 | 1.0 | `checkpoint-11705` | 29.75 |
| Stella-en-1.5B-v5 | 16 (64) | 2e-5 | 0 | 0.5 | `checkpoint-46816` | 32.72 |

* For all-mpnet and Stella, five other configurations were also trained and scored
  (`other_configs_tried` in the config). The one above won the selection.
* ModernBERT was trained with one configuration.

The released checkpoints will be on Hugging Face as `maayans/modernbert-embed-large__ratio-all`,
`maayans/all-mpnet-base-v2__ratio-all` and `maayans/stella_en_1.5B_v5__ratio-all`.

### Step 1: data

```
python src/train/single_data.py --model modernbert|mpnet|stella --out DIR [--data-dir RATIO_DATA_DIR] [--config config/single_retriever.json]
```

* `--out` must not exist yet.
* Writes `DIR/train_multi.parquet`, `DIR/val_multi.parquet` and `DIR/data_info.json`.
* Validation queries: ADDRESS 13,082, BROADEN 495, and SPECIFY 10,000 (a sample of 79,583, seed 0).
  Each query is mapped to its gold sentence's row in `candidates/validation`.
* The script stops if any count differs from the `expected_*` values in the config.

### Step 2: training

```
WANDB_MODE=disabled PYTHONPATH=$PWD torchrun --nproc_per_node=4 src/train/single_train.py \
    --model modernbert|mpnet|stella --data DIR --out RUN_DIR [--config config/single_retriever.json] [--max-train-rows N]
```

* `--data` is the output folder of step 1 for the same `--model`.
* `--max-train-rows N` is for smoke tests only. It uses N random pairs plus the longest batch.
* The script calls `train_model()` of `src/train/3_train_models_hpo_ddp.py` once, unchanged. It replaces
  the model loader and the checkpoint and logging arguments (see the script's docstring).
* Writes `RUN_DIR/checkpoint-<step>/` (weights only after training ends), the final model in `RUN_DIR`,
  and `RUN_DIR/train_run.json`.
* With a GPU count other than 4, the run continues with a warning, but the number of in-batch candidates
  then differs from the released runs.
* `3_train_models_hpo_ddp.py` imports `src/model_utils.py` and `src/dataset_utils.py`, which are not
  in the public repository. `single_common.py` registers minimal stand-ins when they are missing.

### Step 3: checkpoint selection

```
PYTHONPATH=$PWD python src/train/single_select.py --model modernbert|mpnet|stella --data DIR \
    --runs RUN_DIR [RUN_DIR ...] --out selection.json [--gpus 1] [--batch-size 128] [--data-dir RATIO_DATA_DIR] [--config ...]
```

* Every `checkpoint-*` of every run, then the final model, is scored:
  * load in fp32 with a 512-token cap;
  * encode the 361,172-sentence validation pool (`candidates/validation`) and the validation queries;
  * compute exact cosine MRR@10 per move.
* Scores are cached in `RUN_DIR/val_scores.json`, so a rerun scores only new candidates.
* The candidate with the highest unweighted mean of the three moves wins. Ties go to the earliest run
  **in the order given**, then the earliest checkpoint. To reproduce the released selection, give the
  runs in this order:
  * mpnet: `b64-lr2e-5 b64-lr2e-5-wd.01 b64-lr3e-5 b32-lr1e-5 b32-lr3e-5 b16-lr2e-5-wd.01`
  * Stella: `b16-lr2e-5-mgn.5 b16-lr1e-5-mgn.5 b16-lr2e-6 b16-lr5e-6-wd.01-wu.05-mgn.5 b8-lr2e-5-wd.01-wu.05-mgn.5`
  * Stella `b4-lr5e-5-wu.05` did not finish and was not part of the selection.
* Writes `selection.json`, which must not exist yet.

**Stella checkpoints and remote code.** A saved Stella checkpoint points to `NovaSearch/stella_en_1.5B_v5`
for its model code. Without a pin, transformers would fetch that code from the Hub at the default
branch. `single_select.py` therefore loads Stella checkpoints with `code_revision` set to the base
model's pinned revision in `config/single_retriever.json` (`7817065102fd9e1b031fe874e910c01f40b2f001`),
so selection runs the same model code as training. The released `stella_en_1.5B_v5__ratio-all`
carries copies of that revision's `modeling_qwen.py` and `tokenization_qwen.py` and needs no pin.

The test-set evaluation of the single retrievers (silver queries against the 404,371-sentence test pool)
is not part of this folder (see "Not included").

---

## 2. LLM reranking (GPT-5-mini)

`src/rerank/rerank.py` reranks first-stage top-100 lists with `gpt-5-mini-2025-08-07` through the OpenAI
Batch API (`/v1/chat/completions`, 24 h window). The request settings and the prompt (system message
from `SYSTEM_TEMPLATE` and `RELATION`; user message `Query: …` plus the numbered candidates) are
documented at the top of the file:

* reasoning effort medium;
* no `response_format`, `max_completion_tokens`, temperature or seed;
* only queries whose gold is in the top 100 are sent;
* a reply that cannot be parsed, or that stops at the token limit, is retried once.

**Authentication.** Set `OPENAI_API_KEY` in the environment. The official `openai` client reads it.
The code never reads a key from a file, and never prints or stores it.

**Input** `LISTS.jsonl`, one line per query:

```
{"qid": "...", "move": "address|broaden|specify", "query": "<query sentence>",
 "cand_text": ["<candidate 1>", ..., "<candidate 100>"],
 "gold_pos": [3], "rank_first_stage": 3, "own_in_list": false}
```

* `gold_pos` holds the 1-based positions of the gold sentence (and its exact text copies), or `[]`.
* `rank_first_stage` must equal `min(gold_pos)`, or be `null` if the gold is absent.

The code that builds these lists in the paper's setting is not included. In that setting,
the silver queries are ranked against the test pool, and the query's own sentence stays in the pool,
ranked first, and counts as a wrong hit.

**Commands**

```
OPENAI_API_KEY=... python src/rerank/rerank.py run --lists LISTS.jsonl --dir WORKDIR --label NAME --out results.jsonl \
    [--per-file 1500] [--max-active 20] [--poll-seconds 300] [--max-hours 68]
python src/rerank/rerank.py results --lists LISTS.jsonl --dir WORKDIR --label NAME --out results.jsonl   (same flags; offline)
python src/rerank/rerank.py score --lists LISTS.jsonl --results results.jsonl --out DIR
```

* `run` is resumable: run the same command again. Exit code 3 means time ran out (`--max-hours`)
  while batches were still running.
* `WORKDIR` keeps every round's input files, `state.json` and downloaded outputs. Batches are tagged
  in their metadata so that a rerun never pays for the same requests twice. At the end, the run's files
  are deleted from OpenAI's file storage; the local copies stay.
* Only one drive may use a `WORKDIR` at a time (`WORKDIR/lock.json`). If a drive was killed, remove that
  file by hand.
* `results` rebuilds `results.jsonl` from the downloaded files, with no API calls.
* `score` writes:
  * `DIR/ranks.parquet` (`qid`, `move`, `rank_first_stage`, `rank_reranked`);
  * `DIR/rerank.json`: R@1, R@10 and MRR@10 per move before and after reranking, plus counts of
    retries, unparsed replies and invalid indices.

### Comparing two reranked systems

```
python src/rerank/rr_stats.py --pair NAME=A_DIR,B_DIR [--pair ...] --out DIR [--seed 0]
```

* `A_DIR` and `B_DIR` are `rerank.py score` folders for the same queries, in the same order, reranked
  with the same settings. Example: single retriever vs separate retrievers.
* For each move the script reports reranked R@1, R@10 and MRR@10, and A minus B on per-query RR@10 with
  a bootstrap 95% CI and a paired sign-flip p.
* Writes `DIR/results.json` and `DIR/results.md`.

## 3. Significance tests

```
python src/eval/significance.py --ranks RANKS.parquet|.csv --systems A B [C ...] \
    --test A,B,MOVE [--test ...] --out DIR [--seed 0]
```

* `RANKS` has one row per query, with columns `qid`, `move` and `rank_<system>` (rank of the first
  gold; values above 10, NaN or inf count as not found).
* For example, a `rerank.py score` `ranks.parquet` works with `--systems first_stage reranked`.
* Output:
  * MRR@10 with a percentile bootstrap 95% CI (10,000 resamples) per system and move;
  * for each test: the difference, its CI, better/worse/tied counts, and a two-sided paired sign-flip
    permutation p (10,000 permutations).
* p-values are raw. No correction for multiple comparisons is applied.

## 4. Silver filter (GPT-5.4 judge)

Each move has two judging prompts (`config/silver_filter_prompts/`). A pair is kept only if both
accept it.

* The judge sees `querySentence. discourse-marker, goldSentence`: the dataset's `query_term_gold` column
  where present, else it is built from `querySentence`, `queryTerm` and `goldSentence`.
* The prompt goes in the system message, and the string goes in the user message.
* Request settings: reasoning effort medium, verbosity low, `response_format` `json_object`, Batch API.

```
OPENAI_API_KEY=... python src/silver_filter/silver_filter.py run --move address|broaden|specify \
    --pairs PAIRS.parquet --model GPT_5_4_MODEL_ID --dir WORKDIR --label NAME --out DIR \
    [--per-file 1500] [--max-active 20] [--poll-seconds 300] [--max-hours 68]
python src/silver_filter/silver_filter.py results ...   (same arguments; offline, from the downloaded files)
```

* `PAIRS.parquet` is for example `data/<move>/test.parquet`. Items are identified by their row number.
* Writes:
  * `DIR/decisions.parquet`: one row per item and prompt, with decision, parse status, retry flag and
    the raw answer;
  * `DIR/accepted.parquet`: `row`, `accept_both`;
  * `DIR/summary.json`.
* A reply that cannot be parsed after the retry counts as a rejection and is counted.

Notes and open questions:
* The paper's silver set was built with GPT-5.4. The released prompts are byte-identical to the ones
  used. This driver was not used for the paper's run, and it has not been run on GPT-5.4.
* Pass the GPT-5.4 model id with `--model`.
* The requests use JSON output (`json_object`), and the trailing `Input:\n{input_string}` of the two BROADEN
  prompts is removed from the system message, since the input is the user message. Neither choice has been
  checked against the requests of the paper's run.
* The paper's SPECIFY silver set judged a 10K sample of test pairs, stratified by marker. The code for
  that sampling is not included.

---

## Not included

* **No-move baselines:** retrievers trained or evaluated without the move (no instruction, or one model
  without the move signal), and the comparisons with them.
* **Experiments with LLM-generated move sentences:** Inkling 2 Mini generates a sentence that realizes
  the move, which is then used for retrieval.
* The evaluation of the single retrievers on the silver and unfiltered test sets, and the builder of
  the first-stage top-100 lists for reranking (see the note in `rerank.py`).
* The training-set filter experiment with Inkling 2 Mini as the judge, and retraining on the filtered
  pairs.
* The separate per-move retrievers: their training code is `src/train/3_train_models_hpo_ddp.py`.
