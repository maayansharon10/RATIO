"""
colbert_ir_evaluator.py — drop-in InformationRetrievalEvaluator for multi-vector (ColBERT / late-interaction)
models loaded with pylate.models.ColBERT.

Why this exists:
    sentence-transformers' InformationRetrievalEvaluator assumes one vector per text and scores with a single
    matmul. A ColBERT model returns one vector PER TOKEN, needs asymmetric encoding (is_query=True adds the
    [Q] marker + [MASK] query expansion), and scores with MaxSim. PyLate ships its own evaluator subclass, but
    (a) it overrides `compute_metrices`, which sentence-transformers 5.4 no longer calls (`__call__` now calls
    `compute_all_metrics`; `compute_metrices` is only a dead alias), so under 5.4 the override is silently
    bypassed, and (b) it scores ALL queries against each corpus chunk in one MaxSim call, materialising a
    [n_queries, chunk, q_len, d_len] tensor — terabytes for our 94K-query groups.

    This class fixes both: it overrides `compute_all_metrics` (and keeps the `compute_metrices` alias for older
    versions) and additionally chunks over queries (`query_chunk_size`) so the score tensor stays bounded at
    [query_chunk_size, corpus_chunk_size, q_len, d_len].

Everything else — constructor args, CSV file/columns, returned metric dict, primary metric — is inherited
unchanged, so the enrichment/concat code that consumes the CSVs does not need to know the model is multi-vector.

Usage (mirrors the stock evaluator; `model` must already be loaded because score_functions binds to it):
    ir_evaluator = ColBERTInformationRetrievalEvaluator(
        queries=..., corpus=..., relevant_docs=..., name=..., batch_size=..., write_csv=True,
        main_score_function="cosine",
        score_functions={"cosine": model.similarity},   # model.similarity is MaxSim for a pylate ColBERT
        corpus_chunk_size=2000, query_chunk_size=32, ...
    )
    Passing score_functions under the label "cosine" keeps the CSV schema ("cosine-MRR@10", ...) identical to
    every other model's; the real scoring function is recorded separately by the caller (similarity_fn column).
"""

import heapq
import json
import os

import torch
from tqdm.autonotebook import trange

try:
    from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
except ImportError:  # sentence-transformers < 5.4 layout
    from sentence_transformers.evaluation import InformationRetrievalEvaluator


class ColBERTInformationRetrievalEvaluator(InformationRetrievalEvaluator):
    def __init__(self, *args, query_chunk_size: int = 32, **kwargs):
        super().__init__(*args, **kwargs)
        # number of queries scored per MaxSim call. Memory of one call (fp32):
        #   query_chunk_size * corpus_chunk_size * query_length * max_doc_tokens_in_chunk * 4 bytes
        # e.g. 32 * 2000 * 128 * 100 * 4 = 3.3 GB. Lower this (or corpus_chunk_size) on OOM.
        self.query_chunk_size = query_chunk_size

    def _encode_padded(self, model, texts, is_query, prompt_name, prompt, show_progress_bar):
        # pylate ColBERT.encode returns a list of [n_tokens_i, dim] tensors (kept on the model device when
        # convert_to_tensor=True). Pad to [n_texts, max_tokens, dim]; zero rows contribute 0 to the MaxSim
        # max/sum, which is the same approximation PyLate's own evaluator makes.
        embeddings = model.encode(
            texts,
            prompt_name=prompt_name,
            prompt=prompt,
            batch_size=self.batch_size,
            is_query=is_query,
            show_progress_bar=show_progress_bar,
            convert_to_tensor=True,
        )
        return torch.nn.utils.rnn.pad_sequence(embeddings, batch_first=True, padding_value=0)

    def compute_all_metrics(self, model, corpus_model=None, corpus_embeddings=None, output_path=None):
        if corpus_model is None:
            corpus_model = model

        max_k = max(
            max(self.mrr_at_k),
            max(self.ndcg_at_k),
            max(self.accuracy_at_k),
            max(self.precision_recall_at_k),
            max(self.map_at_k),
        )

        # Compute embedding for the queries (once; [n_queries, query_length, dim])
        query_embeddings = self._encode_padded(
            model, self.queries, is_query=True,
            prompt_name=self.query_prompt_name, prompt=self.query_prompt,
            show_progress_bar=self.show_progress_bar,
        )
        n_queries = len(query_embeddings)

        queries_result_list = {}
        for name in self.score_functions:
            queries_result_list[name] = [[] for _ in range(n_queries)]

        # Iterate over chunks of the corpus
        for corpus_start_idx in trange(
            0, len(self.corpus), self.corpus_chunk_size, desc="Corpus Chunks", disable=not self.show_progress_bar
        ):
            corpus_end_idx = min(corpus_start_idx + self.corpus_chunk_size, len(self.corpus))

            # Encode chunk of corpus ([chunk, max_doc_tokens, dim])
            if corpus_embeddings is None:
                sub_corpus_embeddings = self._encode_padded(
                    corpus_model, self.corpus[corpus_start_idx:corpus_end_idx], is_query=False,
                    prompt_name=self.corpus_prompt_name, prompt=self.corpus_prompt,
                    show_progress_bar=False,
                )
            else:
                sub_corpus_embeddings = corpus_embeddings[corpus_start_idx:corpus_end_idx]

            # MaxSim, chunked over queries so the [q, d, q_len, d_len] score tensor stays bounded
            for name, score_function in self.score_functions.items():
                for query_start_idx in range(0, n_queries, self.query_chunk_size):
                    query_end_idx = min(query_start_idx + self.query_chunk_size, n_queries)
                    pair_scores = score_function(
                        query_embeddings[query_start_idx:query_end_idx], sub_corpus_embeddings
                    )

                    # Get top-k values
                    pair_scores_top_k_values, pair_scores_top_k_idx = torch.topk(
                        pair_scores, min(max_k, len(pair_scores[0])), dim=1, largest=True, sorted=False
                    )
                    pair_scores_top_k_values = pair_scores_top_k_values.cpu().tolist()
                    pair_scores_top_k_idx = pair_scores_top_k_idx.cpu().tolist()

                    for local_itr, query_itr in enumerate(range(query_start_idx, query_end_idx)):
                        for sub_corpus_id, score in zip(
                            pair_scores_top_k_idx[local_itr], pair_scores_top_k_values[local_itr]
                        ):
                            corpus_id = self.corpus_ids[corpus_start_idx + sub_corpus_id]
                            if len(queries_result_list[name][query_itr]) < max_k:
                                # heaqp tracks the quantity of the first element in the tuple
                                heapq.heappush(queries_result_list[name][query_itr], (score, corpus_id))
                            else:
                                heapq.heappushpop(queries_result_list[name][query_itr], (score, corpus_id))

            del sub_corpus_embeddings

        for name in queries_result_list:
            for query_itr in range(len(queries_result_list[name])):
                for doc_itr in range(len(queries_result_list[name][query_itr])):
                    score, corpus_id = queries_result_list[name][query_itr][doc_itr]
                    queries_result_list[name][query_itr][doc_itr] = {"corpus_id": corpus_id, "score": score}

        # sentence-transformers >= 5.4 can dump the ranked lists; keep parity when the attribute exists
        if getattr(self, "write_predictions", False) and output_path is not None:
            os.makedirs(output_path, exist_ok=True)
            for name in queries_result_list:
                base_filename = self.predictions_file.replace(".jsonl", f"_{name}.jsonl")
                json_path = os.path.join(output_path, base_filename)
                with open(json_path, mode="w", encoding="utf-8") as fOut:
                    for query_itr in range(len(queries_result_list[name])):
                        results = sorted(queries_result_list[name][query_itr], key=lambda x: x["score"], reverse=True)
                        prediction = {
                            "query_id": self.queries_ids[query_itr],
                            "query": self.queries[query_itr],
                            "results": results,
                        }
                        fOut.write(json.dumps(prediction) + "\n")

        # Compute scores
        scores = {name: self.compute_metrics(queries_result_list[name]) for name in self.score_functions}

        # Output
        for name in self.score_function_names:
            self.output_scores(scores[name])

        return scores

    # sentence-transformers < 5.4 calls this name from __call__
    compute_metrices = compute_all_metrics
