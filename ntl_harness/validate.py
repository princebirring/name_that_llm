"""Check submission.parquet before it is left in /kaggle/working."""
import pandas as pd


def check_submission(path, expected_ids, labels):
    """Return a list of problems (empty when valid). Self-contained so a notebook can use it."""
    frame = pd.read_parquet(path)
    errors = []
    if list(frame.columns) != ["id", "model"]:
        return [f"columns must be ['id','model'], got {list(frame.columns)}"]
    if frame.isnull().any().any():
        errors.append("null values present")
    if frame["id"].duplicated().any():
        errors.append(f"{int(frame['id'].duplicated().sum())} duplicate ids")
    expected = [str(i) for i in expected_ids]
    if sorted(frame["id"].astype(str)) != sorted(expected):
        errors.append("ids do not match test ids exactly (one row per id)")
    elif frame["id"].astype(str).tolist() != expected:
        errors.append("ids are not in test order")
    bad = set(frame["model"].dropna()) - set(labels)
    if bad:
        errors.append(f"labels outside the allowed set: {sorted(bad)}")
    return errors
