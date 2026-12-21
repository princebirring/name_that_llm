"""Validate a name-that-llm submission.parquet.

Usage: python validate_submission.py SUBMISSION.parquet TEST.csv SAMPLE_SUBMISSION.parquet
Label set is taken from the sample submission's training labels file if given via --train,
otherwise from --labels / default of labels seen in train.csv.
"""
import argparse
import sys

import pandas as pd


def validate(sub, test_ids, labels):
    """Return a list of error strings (empty if valid)."""
    errors = []
    if list(sub.columns) != ["id", "model"]:
        errors.append(f"columns must be ['id','model'], got {list(sub.columns)}")
        return errors
    if sub.isnull().any().any():
        errors.append("null values present")
    if sub["id"].duplicated().any():
        errors.append(f"{int(sub['id'].duplicated().sum())} duplicate ids")
    if set(sub["id"]) != set(test_ids) or len(sub) != len(set(test_ids)):
        errors.append("ids do not match test ids exactly (one row per id)")
    bad = set(sub["model"].dropna()) - set(labels)
    if bad:
        errors.append(f"labels outside allowed set: {sorted(bad)}")
    return errors


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("submission")
    p.add_argument("test_csv")
    p.add_argument("train_csv")
    a = p.parse_args(argv)
    sub = pd.read_parquet(a.submission)
    test_ids = pd.read_csv(a.test_csv)["id"]
    labels = pd.read_csv(a.train_csv)["model"].unique()
    errs = validate(sub, test_ids, labels)
    if errs:
        print("INVALID:", *errs, sep="\n  - ")
        return 1
    print(f"OK: {len(sub)} rows, {sub['model'].nunique()} distinct labels, label set size {len(labels)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
