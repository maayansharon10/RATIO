[![Arxiv](https://img.shields.io/badge/arXiv-2608.27394-red?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.27394)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-RATIO-yellow?style=flat-square)](https://huggingface.co/datasets/maayans/RATIO)
[![Website](https://img.shields.io/badge/Project-Website-blue?style=flat-square)](https://maayansharon10.github.io/RATIO/)

# RATIO: A Benchmark for Retrieval Across Typed Ideation Operations in Scientific Literature

[Paper](https://arxiv.org/abs/2608.27394) | [Website](https://maayansharon10.github.io/RATIO/) | [Dataset](https://huggingface.co/datasets/maayans/RATIO) | [Models](#-huggingface-repositories)

---

## What is RATIO?

RATIO (**R**etrieval **A**cross **T**yped **I**deation **O**perations) is a large-scale benchmark for **scientific inspiration retrieval**, where relevance is defined by the *ideation move* a retrieved statement enables, rather than by topical similarity. It defines three ideation moves:

- **ADDRESS** — retrieve potential approaches for a problem stated in the query.
- **BROADEN** — retrieve a more general formulation of the query.
- **SPECIFY** — retrieve a concrete instantiation of the query.

RATIO is built from discourse markers in 1.1M full-text computer science papers, such as "To address this issue" or "More generally", which correspond to the three moves. When a marker opens a sentence, the preceding sentence becomes the query and the rest of the marked sentence becomes the gold sentence, which yields 3M query–gold pairs. Prior work used generic discourse markers, such as *however* and *therefore*, to classify sentence pairs. We instead use markers of ideation moves for *retrieval*, where the marker defines which sentence a retriever should find for a query in a large candidate pool.

Each query has a single gold sentence. Within each split, the three moves share one candidate pool, which also contains distractor sentences. The benchmark uses a temporal split: training pairs come from papers published from 2015 to September 2025, validation pairs from October to December 2025, and test pairs from January 1 to May 5, 2026. Every test paper also appeared after the public release of every retriever and reranker we evaluate.

Each move also has a **silver test set**: a higher-precision subset of the test split, filtered by a human-calibrated LLM judge (GPT-5.4, two prompts per move; a pair is kept only if both prompts accept it). It is the primary evaluation set.

Full details, dataset statistics, and experimental results are in the [paper](https://arxiv.org/abs/2608.27394).


https://github.com/user-attachments/assets/6c6f01cc-487b-4e9b-a6be-048ca731bafe

## 🤗 HuggingFace Repositories

### Dataset

| Resource | Description | Status |
| --- | --- | --- |
| [maayans/RATIO](https://huggingface.co/datasets/maayans/RATIO) | The full benchmark: `address` / `broaden` / `specify` query–gold pairs + shared `candidates` corpus. Each relation config has `train` / `validation` / `test` splits plus a `silver` split (the human-calibrated higher-precision test set) | ✅ Public |

### Models

**Recommended: one retriever for all three moves.** Each single retriever is fine-tuned on the pairs of all three moves, and the move is given as an instruction at the start of each query. For every base model, the single retriever outperforms the separate per-move retrievers on every move. The single ModernBERT-embed-large is the strongest retriever without reranking on every move.

| Model | Checkpoint | Query input | Document input | max_seq_length |
| --- | --- | --- | --- | --- |
| ModernBERT-embed-large (**recommended**) | [`maayans/modernbert-embed-large__ratio-all`](https://huggingface.co/maayans/modernbert-embed-large__ratio-all) | `search_query: Instruct: <move instruction>\nQuery: <text>` | `search_document: <text>` | 512 |
| Stella-en-1.5B-v5 | [`maayans/stella_en_1.5B_v5__ratio-all`](https://huggingface.co/maayans/stella_en_1.5B_v5__ratio-all) | `Instruct: <move instruction>\nQuery: <text>` | `document: <text>` | 512 (trained at 1024) |
| all-mpnet-base-v2 | [`maayans/all-mpnet-base-v2__ratio-all`](https://huggingface.co/maayans/all-mpnet-base-v2__ratio-all) | `query: Instruct: <move instruction>\nQuery: <text>` | `document: <text>` | 384 |

`\n` is a newline. The move instructions (Appendix C of the paper):

- **Address:** Given a scientific statement describing a research problem or limitation, retrieve a passage that addresses, solves, or mitigates that problem.
- **Broaden:** Given a specific scientific statement, retrieve a passage that generalizes it into a broader claim, principle, or framing.
- **Specify:** Given a general scientific statement, retrieve a passage that makes it more concrete through a specific instance, detail, or special case.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("maayans/modernbert-embed-large__ratio-all")
model.max_seq_length = 512

INSTRUCTIONS = {
    "address": "Given a scientific statement describing a research problem or limitation, retrieve a passage that addresses, solves, or mitigates that problem.",
    "broaden": "Given a specific scientific statement, retrieve a passage that generalizes it into a broader claim, principle, or framing.",
    "specify": "Given a general scientific statement, retrieve a passage that makes it more concrete through a specific instance, detail, or special case.",
}

def query_input(sentence, move):
    return f"search_query: Instruct: {INSTRUCTIONS[move]}\nQuery: {sentence}"

query = "Policies exploit flaws in their reward model."
documents = [
    "We penalize the policy with an ensemble of reward models to limit over-optimization.",
    "When a measure becomes a target, it ceases to be a good measure.",
    "Recommender systems that maximize clicks end up promoting clickbait.",
]
doc_emb = model.encode(["search_document: " + d for d in documents])
for move in INSTRUCTIONS:
    scores = model.similarity(model.encode([query_input(query, move)]), doc_emb)[0]
    print(move, documents[int(scores.argmax())])
```

The example sentences are illustrative. Stella needs `trust_remote_code=True`. See each model card for the other base models.

**Separate per-move retrievers.** These are the nine checkpoints of the first release: one per base model and move, the "Tuned" rows of Table 1. Each expects the input format it was trained with.

| Model | Checkpoints |
| --- | --- |
| ModernBERT-embed-large | [ADDRESS](https://huggingface.co/maayans/modernbert-embed-large__ratio-address) · [BROADEN](https://huggingface.co/maayans/modernbert-embed-large__ratio-broaden) · [SPECIFY](https://huggingface.co/maayans/modernbert-embed-large__ratio-specify) |
| stella_en_1.5B_v5 | [ADDRESS](https://huggingface.co/maayans/stella_en_1.5B_v5__ratio-address) · [BROADEN](https://huggingface.co/maayans/stella_en_1.5B_v5__ratio-broaden) · [SPECIFY](https://huggingface.co/maayans/stella_en_1.5B_v5__ratio-specify) |
| all-mpnet-base-v2 | [ADDRESS](https://huggingface.co/maayans/all-mpnet-base-v2__ratio-address) · [BROADEN](https://huggingface.co/maayans/all-mpnet-base-v2__ratio-broaden) · [SPECIFY](https://huggingface.co/maayans/all-mpnet-base-v2__ratio-specify) |

> **Input prefixes.** Each checkpoint expects the input format it was trained with:
> `all-mpnet-base-v2` — `query: ` / `document: ` · `modernbert-embed-large` — `search_query: ` / `search_document: ` · `stella_en_1.5B_v5` — built-in `s2p_query` prompt on queries (`prompt_name="s2p_query"`), `document: ` on documents.
> See each model card for a ready-to-use snippet.

## Results

MRR@10 (%) on the silver test set (17,579 queries, each ranked against the full test pool of 404,371 sentences), from Table 1 of the paper. *Single*: one retriever for all moves, with the move as an instruction. *Separate*: one retriever per move.

| Base model | Setup | Specify | Address | Broaden |
| --- | --- | ---: | ---: | ---: |
| ModernBERT-embed-large | **Single** | **45.1** | **33.1** | **37.9** |
| ModernBERT-embed-large | Separate | 44.1 | 24.5 | 27.3 |
| Stella-en-1.5B-v5 | Single | 43.8 | 32.1 | 31.0 |
| Stella-en-1.5B-v5 | Separate | 41.0 | 20.3 | 20.9 |
| all-mpnet-base-v2 | Single | 38.6 | 27.4 | 32.3 |
| all-mpnet-base-v2 | Separate | 37.0 | 18.7 | 21.8 |
| BM25 (unigram) | – | 17.6 | 8.3 | 10.9 |

Even the best single retriever ranks the gold sentence in its top 10 for only 51.8% of Address and 57.4% of Broaden queries. See the paper for Recall@k, MRR@100, GPT-5-mini reranking, and more baselines.

---

## 💻 Using Our Code

The `src/` directory is organized into three stages, each with its own README and bash run scripts so you can reproduce the full pipeline locally:

- **`src/data/`** — the dataset construction pipeline: marker lexicon construction, corpus mining from full-text papers, filtering, and the temporal split. Run these to build RATIO from scratch.
- **`src/train/`** — relation-specific contrastive fine-tuning of the retrievers. Run these to reproduce the fine-tuned checkpoints for each ideation move.
- **`src/eval/`** — retrieval evaluation and the LLM-judge top-k candidate validation used to build the silver test sets.

See the README in each folder for setup, arguments, and the exact commands to run each step.

The code added for the arXiv v2 revision, with its setup and commands, is described in [`src/README.md`](src/README.md): the single retriever for all three moves (`src/train/single_*.py`, `config/single_retriever.json`, `config/move_instructions.json`), GPT-5-mini listwise reranking (`src/rerank/`), the significance tests (`src/eval/significance.py`), and the LLM silver filter with its prompts (`src/silver_filter/`, `config/silver_filter_prompts/`). The marker lexicon, split into one file per move, is in [`data/lexicons/`](data/lexicons/).

You are welcome to use RATIO to study scientific ideation, train and evaluate retrievers, or for any other purpose. Please cite our paper as described [below](#citation).

> 🚧 **This repository is still under construction.** We are actively cleaning and documenting the pipeline. If anything is unclear or missing, you are welcome to [open an issue](https://github.com/maayansharon10/RATIO/issues) or contact the authors for additional details.

## Citation

If you use this code or data in your research, please cite our paper:

```bibtex
@misc{sharon2026ratiobenchmarkretrievaltyped,
      title={RATIO: A Benchmark for Retrieval Across Typed Ideation Operations in Scientific Literature}, 
      author={Maayan Sharon and Tom Hope},
      year={2026},
      eprint={2608.27394},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.27394}, 
}
```

## Paper's Authors

- [Maayan Sharon](https://github.com/maayansharon10/maayansharon10)
- [Tom Hope](https://tomhoper.github.io/)
