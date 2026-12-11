"""Single retriever, step 2: train one retriever for all three moves with the repo's own train_model().

train_model() of src/train/3_train_models_hpo_ddp.py is called once, unchanged, on the pairs of single_data.py, with
the model's hyperparameters from config/single_retriever.json:
  modernbert  1 epoch, batch 24 per GPU x 4 GPUs (96 in-batch candidates), lr 3e-5, warmup ratio 0.1, max grad norm 1.0,
              max_seq_length 512, ModernBERT's reference_compile off
  mpnet       1 epoch, batch 64 per GPU x 4 GPUs (256 in-batch candidates), lr 3e-5, warmup ratio 0.1, max grad norm 1.0,
              max_seq_length 384 (the model's own)
  stella      1 epoch, batch 16 per GPU x 4 GPUs (64 in-batch candidates), lr 2e-5, warmup ratio 0.1, max grad norm 0.5,
              max_seq_length 1024, trust_remote_code (Stella's own model code)
Everything else is train_model()'s: MultipleNegativesRankingLoss with gather_across_devices (in-batch candidates =
per-GPU batch x number of GPUs), NO_DUPLICATES batches, bf16, gradient checkpointing for ModernBERT and Stella (with a
static DDP graph for ModernBERT), weight decay 0, linear schedule, trainer seed 42.

Changes around train_model() (its code is not edited; these names of the imported module are replaced):
  model loading  the base model is loaded at the pinned revision of the config, with trust_remote_code only for Stella,
                 the config's max_seq_length, and (ModernBERT) reference_compile=False; the run stops if the model has
                 a default prompt (the prefixes are already in the data).
  saving         a checkpoint every 1/8 epoch (all kept) instead of every epoch, with eval_loss on the validation
                 pairs at each checkpoint, and load_best_model_at_end off: the checkpoint is selected afterwards by
                 the mean validation MRR@10 over the three moves (single_select.py), which train_model() cannot do
                 under DDP. Optimizer, scheduler and RNG states are kept only in the newest checkpoint while training
                 runs (so a job can resume) and are deleted from all checkpoints after training.
  logging        logging_steps = 100.

usage: WANDB_MODE=disabled PYTHONPATH=$PWD torchrun --nproc_per_node=4 src/train/single_train.py \
           --model modernbert|mpnet|stella --data DIR_FROM_single_data.py --out RUN_DIR
       [--max-train-rows N]  (smoke test only: N pairs drawn with seed 0 plus the longest batch)
The released runs used 4 GPUs (NVIDIA L40S); the number of GPUs sets the number of in-batch candidates.
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from src.train import single_common as S  # noqa: E402

tm = S.import_train_module()
import torch  # noqa: E402
from transformers import TrainerCallback  # noqa: E402

MODEL_CFG = None  # the model's entry of config/single_retriever.json, set in main()
SETTINGS = {}
_save_steps = None
_logging_steps = 100


class PruneOldStates(TrainerCallback):
    """After each save, rank 0 deletes optimizer, scheduler and RNG states from every checkpoint but the newest."""

    def on_save(self, args, state, control, **kw):
        if not state.is_world_process_zero:
            return
        cks = sorted(glob.glob(os.path.join(args.output_dir, "checkpoint-*")), key=lambda x: int(x.rsplit("-", 1)[1]))
        for ck in cks[:-1]:
            for f in ["optimizer.pt", "scheduler.pt"] + [os.path.basename(x) for x in glob.glob(os.path.join(ck, "rng_state*.pth"))]:
                if os.path.exists(os.path.join(ck, f)):
                    os.remove(os.path.join(ck, f))


_PREV_ARGS, _PREV_TRAINER = tm.SentenceTransformerTrainingArguments, tm.SentenceTransformerTrainer


def _Args(*a, **k):
    k.update(eval_strategy="steps", eval_steps=_save_steps, save_strategy="steps", save_steps=_save_steps,
             save_total_limit=None, load_best_model_at_end=False, logging_steps=_logging_steps)
    k.pop("metric_for_best_model", None)
    k.pop("greater_is_better", None)
    return _PREV_ARGS(*a, **k)


class _Trainer(_PREV_TRAINER):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.add_callback(PruneOldStates())


def _load(model_name, model_path, similarity_fn_name="cosine", device=None, is_eval=False):
    """Replaces model_utils.load_model_sentence_transformers (same signature as train_model() calls it)."""
    from sentence_transformers import SentenceTransformer
    import torch.distributed as dist
    remote = bool(MODEL_CFG["trust_remote_code"])
    ddp = dist.is_available() and dist.is_initialized()
    if remote and ddp and dist.get_rank() != 0:
        dist.barrier()  # rank 0 loads first, so transformers copies the remote code into its modules cache only once
    m = SentenceTransformer(model_path, device=str(device) if device is not None else None,
                            similarity_fn_name=similarity_fn_name, trust_remote_code=remote,
                            revision=MODEL_CFG["base_model_revision"])
    if remote and ddp and dist.get_rank() == 0:
        dist.barrier()
    if getattr(m, "default_prompt_name", None) is not None:
        sys.exit(f"{model_path} has a default prompt {m.default_prompt_name}; the data already holds the prefixes")
    own = m.max_seq_length
    m.max_seq_length = MODEL_CFG["max_seq_length"]
    if "reference_compile" in MODEL_CFG:
        # ModernBERT reads config.reference_compile at every forward: off = mlp(mlp_norm(h)) instead of its
        # torch.compiled copy; same math, no compiled region inside gradient checkpointing
        m[0].auto_model.config.reference_compile = MODEL_CFG["reference_compile"]
    SETTINGS.update({"base_model": model_path, "revision": MODEL_CFG["base_model_revision"], "trust_remote_code": remote,
                     "own_max_seq_length": own, "max_seq_length": m.max_seq_length,
                     "saved_prompts": getattr(m, "prompts", None), "modules": [type(x).__name__ for x in m]})
    tm.print_main(f"model settings: {SETTINGS}", flush=True)
    return m


tm.SentenceTransformerTrainingArguments = _Args
tm.SentenceTransformerTrainer = _Trainer
tm.model_utils.load_model_sentence_transformers = _load


def main():
    global _save_steps, _logging_steps, MODEL_CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["modernbert", "mpnet", "stella"], required=True)
    ap.add_argument("--data", required=True, help="output folder of single_data.py for the same --model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=S.SINGLE_CONFIG_PATH)
    ap.add_argument("--max-train-rows", type=int, default=0, help="smoke test only")
    a = ap.parse_args()
    cfg = S.load_single_config(a.config)
    MODEL_CFG = cfg["models"][a.model]
    _logging_steps = cfg["logging_steps"]
    info = S.load_json(os.path.join(a.data, "data_info.json"))
    if info["model"] != a.model:
        sys.exit(f"{a.data} holds the data of {info['model']}, not {a.model}")

    world = tm.get_world_size()
    tm.validate_ddp_environment(use_ddp=world > 1)
    if world != cfg["world_size"]:
        tm.print_main(f"WARNING: {world} GPU(s); the released runs used {cfg['world_size']}, so the number of in-batch "
                      f"candidates differs", flush=True)
    key, setup = MODEL_CFG["repo_model_key"], MODEL_CFG["repo_query_setup"]
    model_info = dict(tm.utils.load_json(os.path.join(S.REPO, "config", "models", "configModel_cs2_qt5.json"))["models"][key][setup])
    if model_info["base_model_path"] != MODEL_CFG["base_model_path"]:
        sys.exit(f"base model {model_info['base_model_path']} in configModel_cs2_qt5.json, "
                 f"{MODEL_CFG['base_model_path']} in {a.config}")
    hyper = dict(MODEL_CFG["hyperparams"])

    train_ds = S.load_parquet_to_dataset(os.path.join(a.data, "train_multi.parquet"), model_info["columns_setup_dict"])
    smoke = bool(a.max_train_rows)
    if smoke:  # N pairs drawn with seed 0 (all three moves) plus the longest per-step batch, for the worst padding
        import numpy as np
        L = np.maximum(np.fromiter(map(len, train_ds["anchor"]), np.int64, len(train_ds)),
                       np.fromiter(map(len, train_ds["positive"]), np.int64, len(train_ds)))
        idx = np.union1d(np.random.default_rng(0).permutation(len(train_ds))[:a.max_train_rows],
                         np.argsort(L, kind="stable")[-hyper["batch_size"] * world:])
        train_ds = train_ds.select(idx.tolist())
    val_ds = S.load_parquet_to_dataset(os.path.join(a.data, "val_multi.parquet"), model_info["columns_setup_dict"])
    steps_per_epoch = (len(train_ds) // hyper["batch_size"]) // world  # DDP drops the last partial batch
    _save_steps = max(1, steps_per_epoch // cfg["saves_per_epoch"])
    tm.print_main(f"model {key}/{setup}, hyper {hyper}, train pairs {len(train_ds)}, val pairs {len(val_ds)}, "
                  f"world {world}, steps/epoch ~{steps_per_epoch}, checkpoint every {_save_steps} steps", flush=True)
    if tm.is_main_process():
        os.makedirs(a.out, exist_ok=True)
    tm.ddp_barrier()
    t0 = time.time()
    # the run name must contain "modernbert", "mpnet" or "stella": train_model() sets its DDP and gradient
    # checkpointing options from it
    tm.train_model(model_info=model_info, model_name=f"{key}_multimove", hyperparams=hyper,
                   val_dataset=val_ds, train_dataset=train_ds, ir_evaluator_dev=None, output_model_path=a.out)
    minutes = (time.time() - t0) / 60
    if tm.is_main_process():
        cks = sorted(glob.glob(os.path.join(a.out, "checkpoint-*")), key=lambda x: int(x.rsplit("-", 1)[1]))
        st = S.load_json(os.path.join(cks[-1], "trainer_state.json")) if cks else {}
        for ck in cks:
            for f in ("optimizer.pt", "scheduler.pt"):
                if os.path.exists(os.path.join(ck, f)):
                    os.remove(os.path.join(ck, f))
            for f in glob.glob(os.path.join(ck, "rng_state*.pth")):
                os.remove(f)
            if not glob.glob(os.path.join(ck, "*.safetensors")):
                sys.exit(f"{ck} has no safetensors")
        import accelerate
        import sentence_transformers
        import transformers
        rec = {"model": a.model, "repo_model_key": key, "repo_query_setup": setup, "hyperparams": hyper,
               "world_size": world, "in_batch_candidates": hyper["batch_size"] * world, "train_pairs": len(train_ds),
               "val_pairs": len(val_ds), "save_steps": _save_steps, "checkpoints": [os.path.basename(c) for c in cks],
               "train_minutes": round(minutes, 1), "smoke": smoke, "model_settings": SETTINGS,
               "versions": {"torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__,
                            "transformers": transformers.__version__, "accelerate": accelerate.__version__},
               "eval_loss": [h for h in st.get("log_history", []) if "eval_loss" in h],
               "train_loss": [h for h in st.get("log_history", []) if "loss" in h]}
        with open(os.path.join(a.out, "train_run.json"), "w") as f:
            json.dump(rec, f, indent=1, default=str)
        print("[result] " + json.dumps({k: rec[k] for k in ("hyperparams", "train_pairs", "checkpoints")}), flush=True)
    tm.ddp_barrier()


if __name__ == "__main__":
    main()
