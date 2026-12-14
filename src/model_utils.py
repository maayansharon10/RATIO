import os

import pandas as pd
from sentence_transformers import SentenceTransformer, SentenceTransformerModelCardData

from src import utils


# -------------------------------------------------------
# ------------------ process data -----------------------
# -------------------------------------------------------

def get_queries(df, col_name):
    return dict(zip(df['id_q'].tolist(), df[col_name].tolist()))


def get_corpus(df, col_name='goldSentence'):
    return dict(zip(df['id_c'].tolist(), df[col_name].tolist()))


def get_relevant_docs(candidates_df, queries_gold_df, col_name='goldSentence'):
    # map each query id to the id of its gold sentence in the candidates
    relevant_docs_temp_df = pd.merge(queries_gold_df[['id_q', col_name]], candidates_df[['id_c', col_name]],
                                     on=col_name, how='left')
    relevant_docs = {}
    for id_q, id_c in zip(relevant_docs_temp_df['id_q'].tolist(), relevant_docs_temp_df['id_c'].tolist()):
        relevant_docs[id_q] = {id_c}
    return relevant_docs


def get_queries_relevant_docs_and_corpus(queries_gold_path, setup_column_dict, candidates_path=None):
    queries_gold_df = pd.read_parquet(queries_gold_path)
    queries_gold_df = queries_gold_df.reset_index().rename(columns={'index': 'id_q'})
    queries = get_queries(queries_gold_df, setup_column_dict['anchor'])
    print(f"loaded queries with anchor column: {setup_column_dict['anchor']} len {len(queries_gold_df)}", flush=True)

    # the corpus is the candidates file if given, otherwise the gold sentences themselves
    candidates_df = pd.read_parquet(candidates_path) if candidates_path else queries_gold_df
    candidates_df = candidates_df.reset_index().rename(columns={'index': 'id_c'})
    corpus = get_corpus(candidates_df, setup_column_dict['positive'])
    print(f"loaded corpus with positive column: {setup_column_dict['positive']}", flush=True)

    relevant_docs = get_relevant_docs(candidates_df, queries_gold_df, setup_column_dict['positive'])

    assert all(id_c is not None for id_c in relevant_docs.values()), \
        "Some id_q values do not have a corresponding id_c."
    assert len(queries.keys()) == len(relevant_docs.keys()), \
        "Some id_q values do not have a corresponding id_c."

    return queries, relevant_docs, corpus


def get_model_output_path(base_model, version, format_type, query_setup, group_name, temporal_version=None):
    # the temporal level is inserted only when set; the check also catches NaN / "nan" / blanks
    # coming from the info-table column
    has_temporal = (temporal_version is not None
                    and str(temporal_version).strip() != ""
                    and str(temporal_version).strip().lower() != "nan")
    if has_temporal:
        cur_dir = os.path.join("models", base_model, version, str(temporal_version).strip(),
                               format_type, query_setup, group_name)
    else:
        cur_dir = os.path.join("models", base_model, version, format_type, query_setup, group_name)
    utils.create_dir(cur_dir)
    return cur_dir


def get_model_output_sub_path(output_model_path, topic, model_type, split=None):
    if split is not None:
        cur_dir = os.path.join(output_model_path, topic, model_type, split)
    else:
        cur_dir = os.path.join(output_model_path, topic, model_type)
    utils.create_dir(cur_dir)
    return cur_dir


# -------------------------------------------------------
# ------------------ load model -------------------------
# -------------------------------------------------------

def is_colbert_model(model_info):
    # multi-vector (late-interaction) models are marked in the model config with "model_type": "colbert"
    return model_info.get("model_type") == "colbert"


def load_model_sentence_transformers(model_name, model_path, similarity_fn_name, device, is_eval=False,
                                     model_type=None, query_length=None, document_length=None):
    if model_type == "colbert":
        # pylate's ColBERT is a SentenceTransformer subclass that returns one vector per token and scores
        # with MaxSim. Imported here so single-vector runs do not need pylate.
        # query_length / document_length: None keeps the values saved in the model repo.
        from pylate.models import ColBERT
        model = ColBERT(model_path, trust_remote_code=True,
                        query_length=query_length, document_length=document_length)
        print(f"model {model_name} loaded from {model_path} as ColBERT, similarity function "
              f"{model.similarity_fn_name}, query_length {model.query_length}, "
              f"document_length {model.document_length}", flush=True)
    else:
        model = SentenceTransformer(
            model_path,
            model_card_data=SentenceTransformerModelCardData(
                language="en",
                model_name=model_name,
            ),
            similarity_fn_name=similarity_fn_name,
            trust_remote_code=True,
        )
        print(f"model {model_name} loaded from {model_path}, similarity function {similarity_fn_name}", flush=True)
    if "stella_en_1.5B_v5" in model_path:
        model.max_seq_length = 1024
        model._first_module().auto_model.gradient_checkpointing_enable()
        model._first_module().auto_model.config.use_cache = False
        print(f"{model_name}: max_seq_length 1024, gradient checkpointing on, cache off", flush=True)
    if is_eval:
        model = model.eval()
        print(f"model {model_name} loaded in eval mode", flush=True)
    model = model.to(device)
    return model


def get_loss_short(loss: str) -> str:
    if loss == "MultipleNegativesRankingLoss":
        return "MulNegRankLoss"
    return ""


def get_eval_short(eval_type: str) -> str:
    if eval_type == "InformationRetrievalEvaluator":
        return "infoRetEval"
    return ""


def get_model_name(model_info, dataset_info):
    # e.g. "all-mpnet-base-v2__cs1_qt1__transductive__querySentence__allButContrast__MulNegRankLoss__infoRetEval"
    loss_short = get_loss_short(model_info['loss'])
    eval_type_short = get_eval_short(model_info['evaluator']['evaluator_type'])
    return (f"{model_info['base_model']}__{model_info['dataset_version']}__{model_info['format']}"
            f"__{model_info['query_setup']}__{dataset_info['groupName']}__"
            f"{loss_short}__{eval_type_short}")


def get_query_prompt_name(model_info):
    return model_info.get("query_prompt_name")


def get_query_prompt(model_info):
    return model_info.get("query_prompt")
