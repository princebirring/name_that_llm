"""Build a larger test.csv from a small one, to simulate the ~4,000 hidden rows."""
import random

import pandas as pd


def scale_test(test, n_rows, seed=0, augment=True, augment_first=False):
    """Return n_rows rows by repeating `test` with unique ids.

    Repeats are augmented (a few random words dropped) so that caches keyed on the
    exact text cannot make the timing look better than it is. The first copy is untouched unless
    augment_first is set (use it when the rows come from train, so no exact train match can shortcut work).
    """
    if len(test) == 0:
        raise ValueError("test is empty")
    rng = random.Random(seed)
    rows = []
    for i in range(n_rows):
        src = test.iloc[i % len(test)]
        copy = i // len(test)
        text = src["text"]
        if augment and (copy > 0 or augment_first):
            words = text.split(" ")
            keep = [w for w in words if rng.random() > 0.03] or words
            text = " ".join(keep)
        rows.append({"id": src["id"] if copy == 0 else f"{src['id']}__x{copy}", "text": text})
    return pd.DataFrame(rows)
