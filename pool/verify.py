"""python -m pool.verify --data-dir DIR --out DIR  (exit 1 on any failure)"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

from . import load
from .config import CLEAN_LICENCES, LABELS, PANEL_LICENCES, PREFIX_CHARS
from .similarity import RefIndex, max_sims
from .text import norm_key


def check(data_dir: str, out: str, thr: float = 0.3, jobs: int = 4, full_clean: bool = False,
          origins_path: str = os.path.join(os.path.dirname(__file__), "origins.csv")) -> list[str]:
    errs: list[str] = []
    train = load.load_train(data_dir)
    tkeys = {norm_key(t) for t in train["text"]}
    tpref = {k[:PREFIX_CHARS] for k in tkeys}
    idx = RefIndex(train["text"].tolist())
    d = {n: pd.read_parquet(os.path.join(out, f"{n}.parquet")) for n in ("pool_full", "pool_clean", "holdout_panel")}
    flagged = set(pd.read_parquet(os.path.join(data_dir, "pool", "ntl_open_pool.parquet"),
                                  columns=["id", "flag_near_train_prompt"]).query("flag_near_train_prompt")["id"])
    for n, df in d.items():
        keys = [norm_key(t) for t in df["text"]]
        e = sum(k in tkeys for k in keys)
        p = sum(k[:PREFIX_CHARS] in tpref for k in keys)
        if e or p:
            errs.append(f"{n}: {e} exact / {p} 150-char-prefix matches to train")
        # pool_clean is checked to be a subset of pool_full below, so its (expensive)
        # similarity pass is skipped unless --full-clean is given
        if n == "pool_clean" and not full_clean:
            mx = np.zeros(0)
        else:
            mx, _, _ = max_sims(idx, df["text"].tolist(), None, n_jobs=jobs)
        if (mx >= thr).any():
            errs.append(f"{n}: {(mx >= thr).sum()} rows with cosine >= {thr} to train (max {mx.max():.3f})")
        if df["id"].isin(flagged).any():
            errs.append(f"{n}: rows with flag_near_train_prompt")
        bad = set(df["model"]) - set(LABELS)
        if bad:
            errs.append(f"{n}: unknown labels {sorted(bad)}")
        if df["id"].duplicated().any():
            errs.append(f"{n}: duplicate ids")
    pan = d["holdout_panel"]
    pkeys = {norm_key(t) for t in pan["text"]}
    for n in ("pool_full", "pool_clean"):
        df = d[n]
        if set(df["id"]) & set(pan["id"]):
            errs.append(f"panel/{n}: shared ids")
        if pkeys & {norm_key(t) for t in df["text"]}:
            errs.append(f"panel/{n}: shared normalised text")
        if set(df["prompt_cluster"]) & set(pan["prompt_cluster"]):
            errs.append(f"panel/{n}: shared prompt_cluster")
    c = d["pool_clean"]
    if not c["source_license"].isin(CLEAN_LICENCES).all():
        errs.append("pool_clean: licence outside the clean list")
    if c["source_license"].str.contains("SA|NC|unknown|unverified", case=False).any():
        errs.append("pool_clean: share-alike / non-commercial / unknown licence")
    if not pan["source_license"].isin(PANEL_LICENCES).all():
        errs.append("holdout_panel: licence outside the panel list")
    origins = pd.read_csv(origins_path, keep_default_na=False)
    bad_src = set(origins.loc[origins["decision"] != "keep", "source"])
    for n, df in d.items():
        hit = set(df["source"]) & bad_src
        unknown = set(df["source"]) - set(origins["source"])
        if hit or unknown:
            errs.append(f"{n}: rows from removed/unreviewed sources {sorted(hit | unknown)[:5]}")
    if c["flags"].str.contains("kb_proxy_after_ruling").any():
        errs.append("pool_clean: post-ruling proxy rows")
    if not set(c["id"]) <= set(d["pool_full"]["id"]):
        errs.append("pool_clean not a subset of pool_full")
    lic = pd.read_csv(os.path.join(out, "licences.csv"), keep_default_na=False)
    if lic["source"].duplicated().any():
        errs.append("licences.csv lists a source more than once")
    miss = set(d["pool_full"]["source"]) - set(lic.loc[lic["rows_in_full"] > 0, "source"])
    if miss:
        errs.append(f"licences.csv misses sources: {sorted(miss)[:5]}")
    man = json.load(open(os.path.join(out, "manifest.json")))
    for f, h in man.items():
        if hashlib.sha256(open(os.path.join(out, f), "rb").read()).hexdigest() != h:
            errs.append(f"manifest mismatch: {f}")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pool.verify")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--origins", default=os.path.join(os.path.dirname(__file__), "origins.csv"))
    ap.add_argument("--full-clean", action="store_true", help="also recompute similarity for pool_clean")
    a = ap.parse_args(argv)
    errs = check(a.data_dir, a.out, a.thr, a.jobs, a.full_clean, a.origins)
    if errs:
        print("VERIFY FAILED:\n  " + "\n  ".join(errs))
        sys.exit(1)
    print("VERIFY OK")


if __name__ == "__main__":
    main()
