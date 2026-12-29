import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import torch


def seed_everything(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_competition_data(data_dir: str = "/kaggle/input/competitions/name-that-llm"):
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")

    train["text"] = train["text"].fillna("").astype(str)
    test["text"] = test["text"].fillna("").astype(str)

    classes = sorted(train["model"].unique())
    label2id = {c: i for i, c in enumerate(classes)}
    id2label = {i: c for i, c in enumerate(classes)}

    y = train["model"].map(label2id).values
    groups = train["prompt_id"].values

    return train, test, y, groups, classes, label2id, id2label


def get_cv_splits(train: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_splits: int = 5):
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    return list(sgkf.split(train, y, groups))
