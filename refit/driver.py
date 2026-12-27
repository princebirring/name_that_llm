"""Kaggle-side loop: read pool rows through the fork's paired GLM-5.3 INT4 + Flash IQ3
reader, queue by queue, and save the 115-column features per queue (resumable).

Each queue = one `v1_stage` invocation on a frame of FRAME_ROWS rows (max-cover 0.40 gives
~1,200 candidates, then the fork's 184k-token cap decides how many are read). Rows not
read stay in the pool for the next queue. Priorities are encoded as fake base logits so
the fork's mass ordering equals our order (the base blend is not run).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

FRAME_ROWS = 3000
MAX_COVER = "0.40"


def fake_logits(n, labels, glm=("glm-5.3", "glm-5.3-flash")):
    """(n, 18) logits whose GLM mass strictly decreases with row position."""
    z = np.zeros((n, len(labels)))
    for g in glm:
        z[:, labels.index(g)] = 20.0 - 0.005 * np.arange(n)
    return z


def next_frame(rows, done_ids, n=FRAME_ROWS):
    left = rows[~rows["id"].isin(done_ids)]
    return left.iloc[:n].reset_index(drop=True)


def done_ids_in(*dirs):
    ids = set()
    for p in sorted(q for d in dirs for q in Path(d).glob("**/queue_*.npz")):
        with np.load(p, allow_pickle=False) as z:
            ids.update(z["ids"].astype(str).tolist())
    return ids


def run_queue(frame, labels, v1_cmd_base, env, work, out_dir, qno, session="s1"):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    test_csv, logits, dump, report = work / "test.csv", work / "final_logits.npz", work / "xt.npy", work / "report.json"
    for p in (dump, report):
        p.unlink(missing_ok=True)
    frame[["id", "text"]].to_csv(test_csv, index=False)
    np.savez(logits, ids=frame["id"].astype(str).to_numpy().astype("U"), labels=np.array(labels), logits=fake_logits(len(frame), labels))
    cmd = [sys.executable, str(Path(__file__).with_name("dump_wrapper.py")), *v1_cmd_base,
           "--test-csv", str(test_csv), "--final-logits", str(logits), "--report", str(report),
           "--out", str(work / "candidate.parquet"), "--max-cover", MAX_COVER]
    t0 = time.time()
    proc = subprocess.run(cmd, env=dict(env, REFIT_DUMP=str(dump)))
    rep = json.loads(report.read_text()) if report.exists() else {}
    if not dump.exists() or "n_selected" not in rep:
        raise RuntimeError(f"queue {qno}: no feature dump (exit {proc.returncode}, report {rep.get('status')})")
    X = np.load(dump)
    n = int(rep["n_selected"])
    if X.shape != (n, 115) or not np.isfinite(X).all():
        raise RuntimeError(f"queue {qno}: bad dump {X.shape} for n_selected={n}")
    ids = frame["id"].astype(str).to_numpy()[:n]   # the fork reads order[:n] and our order is the frame order
    out = Path(out_dir) / f"queue_{session}_{qno:03d}.npz"
    np.savez(out.with_suffix(".tmp.npz"), ids=ids.astype("U"), X=X)
    os.replace(out.with_suffix(".tmp.npz"), out)
    return {"queue": qno, "rows": n, "seconds": round(time.time() - t0), "exit": proc.returncode}


def main(rows_path, labels, v1_cmd_base, env, work, out_dir, max_queues, stop_after_s, prev_dirs=(), session="s1"):
    rows = pd.read_parquet(rows_path)
    rows["id"] = rows["id"].astype(str)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    qno = len(list(Path(out_dir).glob(f"queue_{session}_*.npz")))
    t_start, log = time.time(), []
    for _ in range(max_queues):
        done = done_ids_in(out_dir, *prev_dirs)
        frame = next_frame(rows, done)
        if not len(frame):
            break
        if log and time.time() - t_start + max(q["seconds"] for q in log) * 1.1 > stop_after_s:
            print("stopping: not enough session time for another queue", flush=True)
            break
        log.append(run_queue(frame, labels, v1_cmd_base, env, work, out_dir, qno, session))
        print("QUEUE", json.dumps(log[-1]), flush=True)
        qno += 1
    Path(out_dir, "session_log.json").write_text(json.dumps(log, indent=1))
    return log
