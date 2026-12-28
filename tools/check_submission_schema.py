"""Check a submission.parquet against the schema of the shipped G0 submission (PRI-26, 0.762 public).

G0 file: columns [id, model], both Arrow `string`, no pandas index column, one row per test id in
test.csv order, every label one of the 18 train labels.

    python tools/check_submission_schema.py SUBMISSION.parquet TEST.csv TRAIN.csv
"""
import json
import sys

import pandas as pd
import pyarrow.parquet as pq

G0_FIELDS = [("id", "string"), ("model", "string")]


def _norm(t):
    return str(t).replace("large_string", "string")


def check(path, test_ids, labels):
    """List of error strings; empty means the schema and content match the G0 submission."""
    errs = []
    schema = pq.ParquetFile(path).schema_arrow
    got = [(f.name, _norm(f.type)) for f in schema]
    if got != G0_FIELDS:
        errs.append(f"fields {got} != G0 {G0_FIELDS}")
        if [n for n, _ in got] != [n for n, _ in G0_FIELDS]:
            return errs
    pm = json.loads((schema.metadata or {}).get(b"pandas", b"{}") or "{}")
    if pm.get("index_columns"):
        errs.append(f"pandas index stored in the file: {pm['index_columns']}")
    df = pd.read_parquet(path)
    if df.isnull().any().any():
        errs.append("null values")
    if df["id"].astype(str).tolist() != [str(i) for i in test_ids]:
        errs.append("ids are not exactly the test ids in test order")
    bad = set(df["model"].dropna()) - set(labels)
    if bad:
        errs.append(f"labels outside the 18: {sorted(bad)}")
    return errs


def main(argv=None):
    p, t, tr = (argv or sys.argv[1:])[:3]
    test_ids = pd.read_csv(t, usecols=["id"], dtype={"id": str})["id"].tolist()
    labels = sorted(pd.read_csv(tr, usecols=["model"])["model"].unique())
    errs = check(p, test_ids, labels)
    print("schema matches G0" if not errs else "MISMATCH:\n  " + "\n  ".join(errs))
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
