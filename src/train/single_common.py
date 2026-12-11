"""Shared helpers for the single retriever (one model for all three moves).

Used by single_data.py, single_train.py and single_select.py:
  * the move instructions and each model's query / document prefixes (config/move_instructions.json);
  * the single-retriever settings (config/single_retriever.json);
  * reading the RATIO dataset files (a local copy, or a pinned revision downloaded from the Hugging Face Hub);
  * importing train_model() from src/train/3_train_models_hpo_ddp.py;
  * an fp32 multi-GPU encoder and the validation MRR@10 used for checkpoint selection.
"""
import concurrent.futures as cf
import importlib
import importlib.util
import json
import os
import sys
import types

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MOVES = ["address", "broaden", "specify"]
INSTRUCTIONS_PATH = os.path.join(REPO, "config", "move_instructions.json")
SINGLE_CONFIG_PATH = os.path.join(REPO, "config", "single_retriever.json")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_single_config(path=SINGLE_CONFIG_PATH):
    return load_json(path)


def query_prefix(repo_model_key, move, path=INSTRUCTIONS_PATH):
    """E.g. ModernBERT, ADDRESS: 'search_query: Instruct: <ADDRESS instruction>\\nQuery: '."""
    mi = load_json(path)
    return mi["query_prefix_template"][repo_model_key].format(instruction=mi["instructions"][move])


def doc_prefix(repo_model_key, path=INSTRUCTIONS_PATH):
    return load_json(path)["doc_prefix"][repo_model_key]


# --------------------------------------------------------------------------- data
def dataset_dir(data_dir=None, cfg=None):
    """Folder that holds <config>/<split>.parquet of maayans/RATIO (the 'data' folder of the dataset repo).
    Without --data-dir, the pinned revision is downloaded with huggingface_hub."""
    if data_dir:
        return data_dir
    from huggingface_hub import snapshot_download
    cfg = cfg or load_single_config()["dataset"]
    root = snapshot_download(repo_id=cfg["repo_id"], repo_type="dataset", revision=cfg["revision"],
                             allow_patterns=["data/*"])
    return os.path.join(root, "data")


def read_split(data_dir, config, split, columns=None):
    import pandas as pd
    return pd.read_parquet(os.path.join(data_dir, config, f"{split}.parquet"), columns=columns)


def val_rows(data_dir, df):
    """Row of each validation pair (querySentence, goldSentence) in candidates/validation.parquet, each row used at
    most once (a query is keyed by its row, so rows must be unique). Pairs not found get -1. The validation pool is
    candidates/validation.parquet in row order, so a pair's row is also the row of its gold sentence in the pool."""
    cand = read_split(data_dir, "candidates", "validation", columns=["querySentence", "goldSentence"])
    free = {}
    for i, k in enumerate(zip(cand["querySentence"], cand["goldSentence"])):
        free.setdefault(k, []).append(i)
    out = []
    for k in zip(df["querySentence"], df["goldSentence"]):
        lst = free.get(k)
        out.append(lst.pop(0) if lst else -1)
    return np.array(out, dtype=np.int64)


def load_parquet_to_dataset(path, columns_setup_dict):
    """Training / validation pairs as a datasets.Dataset with exactly two columns, anchor then positive, renamed from
    the columns named in columns_setup_dict (e.g. querySentence_prompt_search_query -> anchor)."""
    import pandas as pd
    from datasets import Dataset
    order = {"anchor": 0, "positive": 1}
    src = sorted(columns_setup_dict, key=lambda c: order[columns_setup_dict[c]])
    if [columns_setup_dict[c] for c in src] != ["anchor", "positive"]:
        raise ValueError(f"expected one anchor and one positive column, got {columns_setup_dict}")
    df = pd.read_parquet(path, columns=src).rename(columns=columns_setup_dict)[["anchor", "positive"]]
    if df.isna().any().any():
        raise ValueError(f"{path}: missing values in {src}")
    return Dataset.from_pandas(df, preserve_index=False)


# --------------------------------------------------------------------------- the repo's train_model()
def _ensure_module(name, attrs):
    """Register a minimal module under `name` if it cannot be imported, so that the training script imports.
    Note: src/model_utils.py and src/dataset_utils.py are imported by 3_train_models_hpo_ddp.py and
    src/eval/eval_utils.py but are not in the public repository. Once they are added, this fallback is not used."""
    try:
        importlib.import_module(name)
        return
    except ModuleNotFoundError as e:
        if e.name != name:
            raise
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent:
        setattr(importlib.import_module(parent), child, mod)


def _not_available(*_a, **_k):
    raise NotImplementedError("not needed by the single-retriever scripts")


def import_train_module():
    """src/train/3_train_models_hpo_ddp.py as a module (its file name starts with a digit, so it is loaded by path).
    Nothing in the file is changed; the single-retriever scripts patch a few of its names (see single_train.py)."""
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    _ensure_module("src.model_utils", {"load_model_sentence_transformers": _not_available,
                                       "get_queries_relevant_docs_and_corpus": _not_available})
    _ensure_module("src.dataset_utils", {"load_parquet_to_dataset": _not_available})
    spec = importlib.util.spec_from_file_location("ratio_train",
                                                  os.path.join(REPO, "src", "train", "3_train_models_hpo_ddp.py"))
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)
    return tm


# --------------------------------------------------------------------------- encoding and validation MRR@10
class Encoder:
    """fp32 SentenceTransformer, max_seq_length capped at `max_len`, no prompt added (the prefixes are in the text),
    L2-normalised float32 embeddings. With several GPUs: one copy per GPU, contiguous shards encoded in threads,
    results concatenated in input order.

    code_revision: with trust_remote_code, the revision of the repository that holds the model code. A Stella
    checkpoint's config.json points its auto_map at "NovaSearch/stella_en_1.5B_v5--modeling_qwen...", which
    transformers would otherwise fetch from that repository's default branch; passing the base model's pinned revision
    (config/single_retriever.json) runs the same code as in training."""

    def __init__(self, model, gpus=1, batch_size=128, max_len=512, trust_remote_code=False, code_revision=None):
        import torch
        from sentence_transformers import SentenceTransformer
        self.torch, self.bs, self.models = torch, batch_size, []
        pin = {}
        if trust_remote_code and code_revision:
            pin = {"model_kwargs": {"code_revision": code_revision}, "config_kwargs": {"code_revision": code_revision},
                   "tokenizer_kwargs": {"code_revision": code_revision}}
        for i in range(gpus):
            m = SentenceTransformer(model, device=f"cuda:{i}", trust_remote_code=trust_remote_code, **pin)
            m.float()
            if trust_remote_code:
                m[0].auto_model.config.use_cache = False  # encoder use: no key/value cache
            if max_len and (m.max_seq_length or 10 ** 9) > max_len:
                m.max_seq_length = max_len
            m.default_prompt_name = None
            self.models.append(m)

    def _one(self, i, texts):
        return self.models[i].encode(texts, prompt=None, batch_size=self.bs, convert_to_numpy=True,
                                     normalize_embeddings=True, show_progress_bar=False)

    def encode(self, texts):
        texts = list(texts)
        shards = np.array_split(np.arange(len(texts)), len(self.models))
        with cf.ThreadPoolExecutor(len(self.models)) as ex:
            parts = list(ex.map(lambda a: self._one(a[0], [texts[j] for j in a[1]]) if len(a[1]) else None,
                                enumerate(shards)))
        emb = np.concatenate([np.asarray(p, dtype=np.float32) for p in parts if p is not None])
        if emb.shape[0] != len(texts):
            sys.exit("lost texts while encoding")
        if not np.isfinite(emb).all() or np.abs(np.linalg.norm(emb, axis=1) - 1).max() > 1e-2:
            sys.exit("non-finite or zero embeddings")
        return emb

    def close(self):
        import gc
        self.models = []
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def mrr10_by_move(Q, E, rel, moves):
    """MRR@10 (%) per move: exact cosine top 10 over the whole pool on the GPU (fp32, TF32 off); a hit is any pool
    row in rel[i] (every row whose text equals the query's gold text). Nothing is excluded."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    Et = torch.from_numpy(np.ascontiguousarray(E, dtype=np.float32)).cuda()
    rr = np.zeros(len(Q))
    for s in range(0, len(Q), 1024):
        S = torch.from_numpy(np.ascontiguousarray(Q[s:s + 1024], dtype=np.float32)).cuda() @ Et.T
        top = torch.topk(S, 10, dim=1).indices.cpu().numpy()
        for j, row in enumerate(top):
            hit = np.nonzero(np.isin(row, rel[s + j]))[0]
            rr[s + j] = 1.0 / (hit[0] + 1) if hit.size else 0.0
    del Et
    torch.cuda.empty_cache()
    return {m: 100 * float(rr[moves == m].mean()) for m in MOVES}
