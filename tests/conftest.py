import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LABELS = ["alpha", "beta", "gamma"]
STYLE = {"alpha": "the quick brown fox jumps", "beta": "lorem ipsum dolor sit amet", "gamma": "zzz qqq xxx vvv www"}


def make_comp(root, layout="competitions", n_train=60, n_test=12):
    base = Path(root) / ("competitions/name-that-llm" if layout == "competitions" else "name-that-llm")
    base.mkdir(parents=True)
    train = pd.DataFrame(
        {"id": [f"t{i}" for i in range(n_train)],
         "text": [f"{STYLE[LABELS[i % 3]]} sample {i}" for i in range(n_train)],
         "model": [LABELS[i % 3] for i in range(n_train)]}
    )
    test = pd.DataFrame(
        {"id": [f"e{i}" for i in range(n_test)], "text": [f"{STYLE[LABELS[i % 3]]} unseen {i}" for i in range(n_test)]}
    )
    train.to_csv(base / "train.csv", index=False)
    test.to_csv(base / "test.csv", index=False)
    return base, train, test


@pytest.fixture
def comp(tmp_path, monkeypatch):
    root = tmp_path / "input"
    base, train, test = make_comp(root)
    monkeypatch.setenv("NTL_INPUT_ROOT", str(root))
    monkeypatch.setenv("NTL_WORKING_DIR", str(tmp_path / "working"))
    return root, test
