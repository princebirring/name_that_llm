"""End-to-end offline submission driver.

    run(members, ...) resolves every input first (failing loudly, before any model work),
    runs each member under the profiler, blends their probabilities, writes
    submission.parquet and validates it. Nothing is written if validation fails.

A member is a `Spec` (what it needs on disk) plus a `predict(ctx)` callable returning
an (n_test, n_labels) probability array in `ctx.labels` order.
"""
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .budget import budget_table, extrapolate
from .inputs import Member, competition_member, input_root, resolve_all
from .profile import StageProfiler
from .scale import scale_test
from .validate import check_submission


@dataclass
class Spec:
    member: Member
    predict: Callable
    weight: float = 1.0
    load: Callable = None  # optional: load(ctx) -> state, timed as its own 'load' stage


@dataclass
class Context:
    train: pd.DataFrame
    test: pd.DataFrame
    labels: list
    mounts: dict
    state: object = None


def working_dir():
    return Path(os.environ.get("NTL_WORKING_DIR", "/kaggle/working"))


def run(specs, rows=None, out_dir=None, log=print, profile_interval=2.0, target_rows=4000):
    """Run all members and write submission.parquet plus profile.json and budget.md in out_dir.

    rows: if set, the test set is repeated/augmented to this many rows (profiling only; the
    output is then written as submission_scaled.parquet and the real submission is untouched).
    """
    out_dir = Path(out_dir) if out_dir else working_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # 1. every input, before any compute
    mounts = resolve_all([competition_member()] + [s.member for s in specs], log=log)
    comp = mounts["competition"]
    train = pd.read_csv(comp / "train.csv")
    test = pd.read_csv(comp / "test.csv", dtype={"id": str})
    labels = sorted(train["model"].unique())
    expected_ids = test["id"].tolist()
    if rows:
        test = scale_test(test, rows)
    log(f"[run] train {len(train)} rows, test {len(test)} rows, {len(labels)} labels")

    prof = StageProfiler(interval=profile_interval)
    blended = np.zeros((len(test), len(labels)))

    def write_profile(partial=False):
        prof.to_json(out_dir / "profile.json", test_rows=len(test), run_seconds=round(time.time() - t0, 1),
                     partial=partial)
        table = budget_table(extrapolate(prof.records, target_rows), target_rows=target_rows)
        (out_dir / "budget.md").write_text(table + "\n")
        return table

    try:
        for spec in specs:
            ctx = Context(train, test, labels, mounts)
            name = spec.member.name
            if spec.load:
                with prof.stage(f"{name}:load", kind="load"):
                    ctx.state = spec.load(ctx)
            with prof.stage(f"{name}:infer", rows=len(test), kind="infer"):
                probs = np.asarray(spec.predict(ctx), dtype=float)
            if probs.shape != (len(test), len(labels)) or not np.isfinite(probs).all():
                raise ValueError(f"{name}: bad probability array shape {probs.shape} or non-finite values")
            log(f"[run] member {name} done in {prof.records[-1]['wall_s']:.1f} s")
            blended += spec.weight * probs  # weights need not sum to 1: only the argmax is used
    except BaseException:
        if prof.records:  # keep telemetry from the members that ran, including the failed stage
            try:
                write_profile(partial=True)
            except Exception as exc:  # never mask the original error
                log(f"[run] could not write partial profile: {exc!r}")
        raise

    pred = [labels[i] for i in blended.argmax(axis=1)]
    sub = pd.DataFrame({"id": test["id"].tolist(), "model": pred})
    path = out_dir / ("submission_scaled.parquet" if rows else "submission.parquet")
    sub.to_parquet(path, index=False)
    errors = check_submission(path, test["id"].tolist() if rows else expected_ids, labels)
    if errors:
        path.unlink()
        raise ValueError("invalid submission, file removed: " + "; ".join(errors))
    table = write_profile()
    log(f"[run] wrote {path} ({len(sub)} rows)")
    log(table)
    return sub
