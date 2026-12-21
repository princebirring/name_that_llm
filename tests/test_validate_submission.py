import pandas as pd

from validate_submission import validate

LABELS = ["a", "b"]
IDS = ["1", "2"]


def ok():
    return pd.DataFrame({"id": IDS, "model": ["a", "b"]})


def test_valid():
    assert validate(ok(), IDS, LABELS) == []


def test_missing_column():
    assert validate(ok().rename(columns={"model": "m"}), IDS, LABELS)


def test_null():
    s = ok(); s.loc[0, "model"] = None
    assert any("null" in e for e in validate(s, IDS, LABELS))


def test_duplicate():
    s = pd.DataFrame({"id": ["1", "1"], "model": ["a", "a"]})
    assert any("duplicate" in e for e in validate(s, IDS, LABELS))


def test_bad_label():
    s = ok(); s.loc[0, "model"] = "zzz"
    assert any("outside" in e for e in validate(s, IDS, LABELS))


def test_missing_id():
    assert validate(ok().iloc[:1], IDS, LABELS)
