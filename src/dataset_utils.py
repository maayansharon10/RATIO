import pandas as pd
from datasets import Dataset

from src.utils import MULTIPLE_NEGATIVE_RANKING_LOSS


def load_parquet_to_dataset(dataset_path: str, loss_setup, columns_setup_dict) -> Dataset:
    ds_columns = list(columns_setup_dict.values())
    if loss_setup != MULTIPLE_NEGATIVE_RANKING_LOSS:
        raise NotImplementedError(f"loss setup {loss_setup} not implemented yet")
    df = pd.read_parquet(dataset_path, engine='pyarrow')
    df = df.rename(columns=columns_setup_dict)[ds_columns]
    dataset = Dataset.from_pandas(df)
    print(f"loaded dataset from path {dataset_path}\nwith columns {ds_columns}", flush=True)
    return dataset
