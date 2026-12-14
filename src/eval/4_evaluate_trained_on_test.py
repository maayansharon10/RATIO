#!/usr/bin/env python3
"""
4_evaluate_trained_on_test.py — step 4: test-set evaluation.

Refactored out of 3_train_models_hpo_ddp.py's main with identical outputs: loads the
final model trained by step 3 for one (base model, group, setup), evaluates it on the
reported groups' test sets (the three relation groups plus `all` — cross-group
transfer), and writes the same CSVs the in-training evaluation used to write.

The same script evaluates baselines and the silver test set:
    --model_status baseline   loads the config's base_model_path (the model before fine-tuning)
    --model_path PATH         loads PATH (a local folder or a Hugging Face ID) instead
    --split silver            reads the info table's test_queries_silver_path column instead of
                              test_queries_gold_path; groups without it (e.g. `all`) are skipped
    --single_retriever M       evaluates a single retriever for all three moves (M: modernbert, mpnet or
                              stella; default model maayans/<model>__ratio-all, or --model_path). Queries
                              and candidates are built from the raw querySentence / goldSentence with the
                              move instruction and prefixes of config/move_instructions.json, as in
                              training (src/train/single_data.py); max_seq_length as in
                              config/single_retriever.json (capped at 512). --group_name defaults to `all`;
                              groups without a single move (`all`) are skipped.
Multi-vector models ("model_type": "colbert" in the model config) are loaded with pylate and
scored with ColBERTInformationRetrievalEvaluator (MaxSim).

Inputs:
    Same selection args as step 3 (--model_name / --group_name / --query_setup /
    --format), the model config, and step 2's datasets_info_table.

Outputs (under <model output path>/final/eval/<model_status>/<split>/, where <split> is
test or test_silver; with --model_path, in a sub-dir named after the model path):
    Information-Retrieval_evaluation_<split>_<group>_results_with_headers.csv  per group
    all_model_evals_on_test_<timestamp>.csv                                    combined

Usage:
    python src/eval/4_evaluate_trained_on_test.py \
        --model_name all-mpnet-base-v2 --group_name more_generally \
        --query_setup querySentence_prompt --format transductive [--split silver] \
        [--model_status baseline] [--model_path PATH]
    python src/eval/4_evaluate_trained_on_test.py --single_retriever modernbert --split silver \
        --dataset-info-table INFO_WITH_SILVER.parquet.gz
"""

import argparse
import gc
import os
from datetime import datetime

import pandas as pd
import torch

import src.model_utils as model_utils
import src.utils as utils
from src.eval.eval_utils import auto_eval_add_model_info_and_save, get_ir_evaluator_set

# Cross-dataset eval scope: the 3 relation groups + the full `all` corpus.
# Other groups (allButContrast, similarity/specificity subtypes, ...) are skipped:
# their test files lack the derived query columns some setups need and they are
# not reported.
EVAL_GROUPS = {"all", "Solving_problems_improvements_mitigation",
               "more_generally", "more_specific"}

# The move of each relation group (as in data/lexicons/make_lexicons.py), for --single_retriever.
GROUP_TO_MOVE = {"Solving_problems_improvements_mitigation": "address",
                 "more_generally": "broaden",
                 "more_specific": "specify"}


def main(args):
    print(f"=========================================================\n"
          f"=========== start 4_evaluate_trained_on_test ============\n"
          f"=========================================================\n"
          f"---- start time {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
          f"args: {args}", flush=True)

    ds_info = pd.read_parquet(args.dataset_info_table)
    ds_info = ds_info[(ds_info['format'] == args.format) | (ds_info['format'] == "all")]
    if args.single_retriever:
        from src.train import single_common as single
        single_cfg = single.load_single_config()
        single_model = single_cfg["models"][args.single_retriever]
        args.model_name, args.query_setup = single_model["repo_model_key"], single_model["repo_query_setup"]
        args.group_name = args.group_name or "all"
        args.model_path = args.model_path or f"maayans/{single_model['repo_model_key']}__ratio-all"
        args.model_status = utils.TRAINED
        single_max_seq_length = min(single_model["max_seq_length"], single_cfg["selection_max_seq_length_cap"])
    model_info = utils.load_json(args.config_model_path)["models"][args.model_name][args.query_setup]
    print(f"query setup: {args.query_setup}\nmodel_info: \n{model_info}", flush=True)

    queries_col = f"{utils.TEST}_queries_gold_path" if args.split == "test" else f"{utils.TEST}_queries_silver_path"
    split_name = utils.TEST if args.split == "test" else f"{utils.TEST}_silver"
    if queries_col not in ds_info.columns:
        raise ValueError(f"the info table has no {queries_col} column; for --split silver, add it with the path "
                         f"of each group's silver queries file")
    is_trained = args.model_status == utils.TRAINED

    for index, dataset_info in ds_info.iterrows():
        if dataset_info['groupName'] != args.group_name:
            continue

        model_name_to_eval = model_utils.get_model_name(model_info, dataset_info) if is_trained \
            else model_info['base_model']
        temporal_version = dataset_info.get("temporal_version", "")
        output_model_path = model_utils.get_model_output_path(
            base_model=model_info['base_model'],
            version=model_info["dataset_version"],
            format_type=model_info["format"],
            query_setup=model_info["query_setup"],
            group_name=f"{args.group_name}",
            temporal_version=temporal_version
        )
        # Step 3 saves the final model here; provenance columns record the loaded path,
        # matching the previous in-training evaluation exactly for trained models.
        output_model_path_final = utils.concat_directories(output_model_path, "final")
        if args.model_path:
            model_path = model_name_to_eval = args.model_path
        elif is_trained:
            model_path = output_model_path_final
        else:
            model_path = model_info["base_model_path"]
        print(f"loading {args.model_status} model from {model_path}", flush=True)
        model = model_utils.load_model_sentence_transformers(
            model_name=model_name_to_eval,
            model_path=model_path,
            similarity_fn_name="cosine",
            device="cuda:0" if torch.cuda.is_available() else "cpu",
            is_eval=True,
            model_type=model_info.get("model_type"),
            query_length=model_info.get("query_length"),
            document_length=model_info.get("document_length"),
        )
        if args.single_retriever:
            model.max_seq_length = single_max_seq_length
            print(f"single retriever: max_seq_length set to {single_max_seq_length}", flush=True)

        # Multi-vector models: MaxSim under the "cosine" label, so the CSV columns stay "cosine-*";
        # the real scoring function goes to the similarity_fn column.
        if model_utils.is_colbert_model(model_info):
            from src.eval.colbert_ir_evaluator import ColBERTInformationRetrievalEvaluator
            evaluator_kwargs = {"evaluator_cls": ColBERTInformationRetrievalEvaluator,
                                "score_functions": {"cosine": model.similarity},
                                "query_chunk_size": model_info.get("eval_query_chunk_size", 32)}
            similarity_fn = model.similarity_fn_name
        else:
            evaluator_kwargs = {}
            similarity_fn = None

        model_eval_path_on_dataset_lst = []
        eval_test_path = model_utils.get_model_output_sub_path(
            output_model_path_final, "eval", args.model_status, split_name
        )
        if args.model_path:
            eval_test_path = os.path.join(eval_test_path, args.model_path.strip("/").replace("/", "__"))
            utils.create_dir(eval_test_path)
        # Prompt provenance recorded in the CSV alongside the scores.
        query_prompt = model_utils.get_query_prompt(model_info)
        query_prompt_name = model_utils.get_query_prompt_name(model_info)
        if args.single_retriever:
            query_prompt = single.load_json(single.INSTRUCTIONS_PATH)["query_prefix_template"][args.model_name]
        for index_eval, dataset_info_eval in ds_info.iterrows():
            group_name_eval = dataset_info_eval['groupName']
            if group_name_eval not in EVAL_GROUPS:
                print(f"-- skip cross-dataset eval on {group_name_eval} (not in EVAL_GROUPS)", flush=True)
                continue
            if pd.isna(dataset_info_eval[queries_col]):
                print(f"-- skip {group_name_eval}: no {queries_col}", flush=True)
                continue
            if args.single_retriever and group_name_eval not in GROUP_TO_MOVE:
                print(f"-- skip {group_name_eval}: --single_retriever needs one move per group", flush=True)
                continue
            print(f"---------------------------------------\n"
                  f"--- start eval model {model_name_to_eval} on dataset "
                  f"{dataset_info_eval['groupName']}\n"
                  f"---- start time {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                  f"index {index_eval} dataset_info : {dataset_info_eval}\n")
            print(f"-- loading {queries_col} "
                  f"{dataset_info_eval[queries_col]}\n"
                  f"-- loading test_candidates_path "
                  f"{dataset_info_eval['test_candidates_path']}\n", flush=True)
            if args.single_retriever:
                # raw sentences plus the move's query prefix and the document prefix, built as in single_data.py
                move = GROUP_TO_MOVE[group_name_eval]
                test_queries, test_relevant_docs, test_corpus = \
                    model_utils.get_queries_relevant_docs_and_corpus(
                        dataset_info_eval[queries_col],
                        {"anchor": "querySentence", "positive": "goldSentence"},
                        dataset_info_eval['test_candidates_path']
                    )
                q_prefix, d_prefix = single.query_prefix(args.model_name, move), single.doc_prefix(args.model_name)
                test_queries = {k: q_prefix + v for k, v in test_queries.items()}
                test_corpus = {k: d_prefix + v for k, v in test_corpus.items()}
            else:
                test_queries, test_relevant_docs, test_corpus = \
                    model_utils.get_queries_relevant_docs_and_corpus(
                        dataset_info_eval[queries_col],
                        model_info['setup_column_dict'],
                        dataset_info_eval['test_candidates_path']
                    )

            test_name = f"{split_name}_{group_name_eval}"
            torch.cuda.empty_cache()

            ir_evaluator_test = get_ir_evaluator_set(
                dataset_info_eval, utils.TEST, test_name,
                model_info['setup_column_dict'],
                batch_size=model_info.get("eval_batch_size", 16),
                preloaded=(test_queries, test_relevant_docs, test_corpus),
                **evaluator_kwargs
            )

            print(f"---- start eval with evaluator time "
                  f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                  f"eval_test_path {eval_test_path}", flush=True)
            eval_test_res = ir_evaluator_test(model, eval_test_path)
            print(f"---- auto evaluate model on {split_name} set saved to "
                  f"{eval_test_path}:\nwith results:\n{eval_test_res}")

            ret_rank_res_path = auto_eval_add_model_info_and_save(
                eval_test_path, model_name_to_eval,
                model_info["base_model_path"],
                args.model_status,
                model_path, split_name,
                dataset_info_eval[queries_col],
                len(test_queries),
                dataset_info_eval['test_candidates_path'],
                len(test_corpus),
                test_name, args.group_name if is_trained else utils.BASELINE, group_name_eval,
                model_info["query_setup"],
                "in_batch" if is_trained else None,
                query_prompt, query_prompt_name,
                similarity_fn=similarity_fn
            )
            model_eval_path_on_dataset_lst.append(ret_rank_res_path)
            del test_corpus, test_queries, test_relevant_docs
            gc.collect()

        print(f"---------------------------------------")
        all_res_model = pd.concat([pd.read_csv(path) for path in model_eval_path_on_dataset_lst])
        print(f"all_res_model on model {model_name_to_eval} evaluated. "
              f"number of evals:\n{len(all_res_model)}", flush=True)
        # FRONT_COLS_NEW first, remaining columns sorted. Defensive: only front-order
        # columns that actually exist, and append EVERY other column (so new ones like
        # negatives_type / query_prompt are never dropped even if the FRONT_COLS_*
        # constants predate them).
        cols = list(all_res_model.columns)
        front = [c for c in utils.FRONT_COLS_NEW if c in cols]
        back = sorted(c for c in cols if c not in front)
        all_res_model = all_res_model[front + back]
        all_res_model_path = os.path.join(
            eval_test_path,
            f"all_model_evals_on_test_{datetime.now().strftime('%Y-%m-%d__%H:%M')}.csv"
        )
        all_res_model.to_csv(all_res_model_path, index=False)
        print(f"----- all_res_model saved to {all_res_model_path}. "
              f"end time {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

    print(f"----- end time {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-model-path',
                        default="config/models/configModel_cs2_qt5.json",
                        help='Path to the model JSON configuration file')
    parser.add_argument('--dataset-info-table',
                        default='data/original_split/cs2_qt5/temporal_cutoff_2026_valQ4/all/datasets_info_table/'
                                's2orc_filtered__vcs2_qt5_byQueryTermV5__all_temporal_cutoff_2026_valQ4__datasets_info_table.parquet.gz',
                        help='Path to the datasets_info_table parquet written by step 2 '
                             '(default: the paper run, qt5 + temporal_cutoff_2026_valQ4)')
    parser.add_argument('--model_name',
                        default='all-mpnet-base-v2',
                        help='name of the trained model to evaluate (key in the model config)')
    parser.add_argument('--query_setup',
                        default='querySentence_prompt',
                        help='setup the model was trained with')
    parser.add_argument('--format',
                        default='transductive',
                        help='transductive or inductive format')
    parser.add_argument('--group_name',
                        help='group name the model was trained on', type=str)
    parser.add_argument('--split', default='test', choices=['test', 'silver'],
                        help='test: the unfiltered test set (test_queries_gold_path); '
                             'silver: the silver test set (test_queries_silver_path in the info table)')
    parser.add_argument('--model_status', default=utils.TRAINED, choices=[utils.TRAINED, utils.BASELINE],
                        help='trained: the final model of step 3; baseline: the base model before fine-tuning')
    parser.add_argument('--model_path', default=None,
                        help='optional: evaluate this model (local folder or Hugging Face ID) instead')
    parser.add_argument('--single_retriever', default=None, choices=['modernbert', 'mpnet', 'stella'],
                        help='evaluate a single retriever for all three moves (config/single_retriever.json); '
                             'sets --model_name / --query_setup, and --model_path to maayans/<model>__ratio-all '
                             'unless given')
    args = parser.parse_args()
    main(args)
