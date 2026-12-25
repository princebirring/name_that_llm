"""python -m pool.build --data-dir DIR --out DIR --seed 42"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import filters, load
from .clusters import assign_clusters, is_prompt_based, select_panel_clusters
from .config import (CLEAN_LICENCES, PANEL_LICENCES, KIMI_PANEL_OK, KIMI_WEIGHT_OTHER, KIMI_WEIGHTS, LABELS, OUT_COLUMNS,
                     PREFIX_CHARS, REASONS, LEAK_REASONS)
from .similarity import RefIndex, max_sims
from .text import norm_key


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def workers_rss_gb() -> float:
    """Summed resident size of live worker processes (sampled while they are still up)."""
    try:
        import psutil
        return sum(c.memory_info().rss for c in psutil.Process().children(recursive=True)) / 2 ** 30
    except Exception:
        return 0.0


def peak_ram_gb(workers_gb: float = 0.0) -> tuple[float, float]:
    scale = 1.0 if sys.platform == "darwin" else 1024.0
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 2 ** 30
    return own, workers_gb


def flags_col(df: pd.DataFrame) -> pd.Series:
    parts = [
        np.where(df["flag_kb_proxy"], "kb_proxy,", ""),
        np.where(df["flag_kb_proxy_after_ruling"], "kb_proxy_after_ruling,", ""),
        np.where(df["kimi_r"] != "", "kimi_reasoning_" + df["kimi_r"] + ",", ""),
        np.where(df["claude_addition"], "claude24k_addition,", ""),
        np.where(df["licence"].str.contains("unverified"), "licence_unverified,", ""),
    ]
    s = parts[0].astype(object)
    for p in parts[1:]:
        s = s + p
    return pd.Series(s, index=df.index).str.rstrip(",")


def assemble(df: pd.DataFrame, cols=OUT_COLUMNS) -> pd.DataFrame:
    out = pd.DataFrame({
        "id": df["id"], "text": df["text"], "model": df["model"], "source": df["source"],
        "source_license": df["licence"], "prompt_cluster": df["prompt_cluster"],
        "weight": df["weight"].astype("float32"), "gen_reasoning": df["gen_reasoning"],
        "flags": df["flags"],
    })
    return out[cols].sort_values("id", kind="mergesort").reset_index(drop=True)


def run(args) -> dict:
    t0 = time.time()
    stats: dict = {"args": {k: v for k, v in vars(args).items()}}
    dd = args.data_dir
    os.makedirs(args.out, exist_ok=True)

    # 1. load -------------------------------------------------------------------
    train = load.load_train(dd)
    train["key"] = [norm_key(t) for t in train["text"]]
    train_prompts = load.load_train_prompts(dd)
    pool = load.load_pool(dd)
    claude = load.load_claude(dd)
    stats["columns"] = {"pool": [c for c in pd.read_parquet(os.path.join(dd, "pool", "ntl_open_pool.parquet")).columns],
                        "claude": list(pd.read_parquet(os.path.join(dd, "claude", "claude_generations.parquet")).columns)}
    stats["rows_in_pool"] = len(pool)
    stats["rows_in_claude"] = len(claude)
    pool = filters.add_keys(pool)
    claude = filters.add_keys(claude)
    pool["claude_addition"] = False
    claude["claude_addition"] = True
    # claude replays are kept (they get logged as exclusions); other rows only if new to the pool
    pool_keys = set(pool["key"])
    already = claude["key"].isin(pool_keys) & ~claude["claude_replay"]
    stats["claude_already_in_pool"] = int(already.sum())
    replay_keys = set(claude.loc[claude["claude_replay"], "key"])
    claude = claude[~already]
    df = pd.concat([pool, claude], ignore_index=True)
    assert df["id"].is_unique, "row ids must be unique"
    del pool, claude
    origins = load.load_origins(args.origins)
    missing = sorted(set(df["source"]) - set(origins["source"]))
    if missing:  # fail closed: unreviewed sources are removed and listed in licences.csv
        origins = pd.concat([origins, pd.DataFrame({
            "source": missing, "kaggle_licence": "", "decision": "remove", "origin": "unreviewed",
            "origin_class": "unreviewed", "origin_evidence": "source not listed in origins.csv"})], ignore_index=True)
    pool_strings = df.groupby("source")["licence_raw"].agg(lambda s: sorted(set(s))).to_dict()
    lic_map = load.source_licences(pool_strings, origins, args.accept_readme_licence)
    df["licence"] = df["source"].map(lic_map)
    stats["licence_mismatch"] = {
        s: [sorted({load.normalise_licence(r) for r in raws}), lic_map[s]] for s, raws in pool_strings.items()
        if sorted({load.normalise_licence(r, args.accept_readme_licence) for r in raws}) != [lic_map[s]]}
    stats["multi_licence_strings"] = {s: raws for s, raws in pool_strings.items() if len(raws) > 1}
    kr = df["gen_reasoning"].str.strip().str.lower().replace("", "unknown")
    df["kimi_r"] = np.where(df["model"].eq("kimi-k3") & (kr != "high"), kr, "")  # non-high kimi rows (flagged)
    df["kimi_row"] = df["model"].eq("kimi-k3")
    df["kimi_reason"] = np.where(df["kimi_row"], kr, "")
    stats["rows_in"] = len(df)
    stats["in_by_source"] = df["source"].value_counts().to_dict()
    stats["in_by_label"] = df["model"].value_counts().to_dict()
    t_load = time.time()

    # 2. similarities --------------------------------------------------------------
    train_keys = set(train["key"])
    train_prefixes = {k[:PREFIX_CHARS] for k in train["key"]}
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    fold_of = np.zeros(len(train), dtype=int)
    for f, (_, te) in enumerate(sgkf.split(train["text"], train["model"], train["prompt_id"])):
        fold_of[te] = f
    idx = RefIndex(train["text"].tolist())
    known = df["model"].isin(LABELS).to_numpy()
    max_train = np.zeros(len(df), np.float32)
    fold_max = np.zeros((len(df), 5), np.float32)
    kn = np.flatnonzero(known)
    mx, _, pg = max_sims(idx, df["text"].iloc[kn].tolist(), fold_of, chunk=2000, n_jobs=args.jobs)
    max_train[kn] = mx
    fold_max[kn] = pg
    # prompts
    pidx = RefIndex(train_prompts)
    uniq = pd.Series(df["prompt_text"].str.strip().unique())
    uniq = uniq[uniq != ""].tolist()
    pmx, _, _ = max_sims(pidx, uniq, None, chunk=2000, n_jobs=args.jobs)
    pmap = dict(zip(uniq, pmx))
    max_prompt = df["prompt_text"].str.strip().map(pmap).astype("float64").to_numpy()
    workers_gb = workers_rss_gb()
    t_sim = time.time()

    # 3. exclusions ----------------------------------------------------------------
    sims = {"max_train": max_train, "max_prompt": max_prompt, "near_dup_thr": args.near_dup_thr,
            "prompt_thr": args.prompt_thr, "passage_thr": args.passage_thr}
    masks = filters.leak_masks(df, train_keys, train_prefixes, replay_keys, sims)
    masks.update(filters.origin_masks(df, origins))
    masks.update(filters.fidelity_masks(df, kimi_keep=tuple(args.kimi_keep.split(",")) if args.kimi_keep else None))
    leak_reason = filters.assign_reasons({k: v for k, v in masks.items() if k in LEAK_REASONS}, len(df))
    alive = leak_reason == ""
    dup = filters.exact_dup_mask(df, alive)
    masks["exact_dup_pool"] = dup
    reason = filters.assign_reasons(masks, len(df), dup)
    df["reason"] = reason
    stats["standalone"] = {k: int(v.sum()) for k, v in masks.items()}
    stats["marginal"] = pd.Series(reason[reason != ""]).value_counts().to_dict()
    stats["thresholds"] = {"near_dup": args.near_dup_thr, "prompt": args.prompt_thr, "passage": args.passage_thr}
    stats["removed_by_threshold"] = {
        f"passage_cos>={t}": int((max_train >= t).sum()) for t in (0.2, 0.25, args.passage_thr, 0.4, 0.5, args.near_dup_thr)}
    stats["removed_by_threshold"].update({
        f"prompt_cos>={t}": int(np.nansum(max_prompt >= t)) for t in (0.2, 0.25, args.prompt_thr, 0.4, 0.5)})
    stats["prompt_text_rows"] = int((df["prompt_text"].str.strip() != "").sum())
    log = df.loc[reason != "", ["id", "source", "model"]].copy()
    log["reason"] = reason[reason != ""]
    log["max_train_cos"] = max_train[reason != ""]
    log = log.sort_values("id", kind="mergesort").reset_index(drop=True)
    stats["excl_by_reason_source"] = pd.crosstab(log["source"], log["reason"]).to_dict()
    stats["excl_by_reason_label"] = pd.crosstab(log["model"], log["reason"]).to_dict()
    stats["rows_out"] = int((reason == "").sum())
    stats["removal_fraction"] = 1 - stats["rows_out"] / len(df)

    # 4-5. variants + clusters ------------------------------------------------------
    kept = df[reason == ""].copy()
    kept["row"] = np.flatnonzero(reason == "")
    kept["prompt_cluster"] = assign_clusters(kept, args.seed)
    kmult = kept["kimi_reason"].map(lambda r: KIMI_WEIGHTS.get(r, KIMI_WEIGHT_OTHER)).astype("float32")
    kept["weight"] = np.where(kept["kimi_row"], kept["weight"] * kmult, kept["weight"]).astype("float32")
    kept["flags"] = flags_col(kept)
    kept["clean_ok"] = kept["licence"].isin(CLEAN_LICENCES) & ~kept["flag_kb_proxy_after_ruling"]
    # evaluation-only panel may keep share-alike text; kb-proxy rows after the ruling stay out
    kept["panel_lic_ok"] = kept["licence"].isin(PANEL_LICENCES) & ~kept["flag_kb_proxy_after_ruling"]

    # 6. holdout panel --------------------------------------------------------------
    panel_ok = kept["panel_lic_ok"] & (~kept["kimi_row"] | kept["kimi_reason"].isin(KIMI_PANEL_OK))  # kimi: high/default only
    cand = kept[panel_ok & is_prompt_based(kept["prompt_cluster"])]
    chosen = select_panel_clusters(cand[["prompt_cluster", "model", "weight"]], args.panel_clusters, args.panel_per_label)
    in_panel_cluster = kept["prompt_cluster"].isin(set(chosen))
    panel = kept[in_panel_cluster & panel_ok]
    stats["panel_clusters"] = len(chosen)
    stats["panel_rows_dropped_from_training_noncandidate"] = int((in_panel_cluster & ~panel_ok).sum())
    full = kept[~in_panel_cluster]
    clean = full[full["clean_ok"]]
    t_sel = time.time()

    outs = {"pool_full.parquet": assemble(full), "pool_clean.parquet": assemble(clean),
            "holdout_panel.parquet": assemble(panel)}
    for name, d in outs.items():
        d.to_parquet(os.path.join(args.out, name), index=False, compression="zstd")
    log.to_parquet(os.path.join(args.out, "exclusion_log.parquet"), index=False, compression="zstd")
    panel_sha = sha256_file(os.path.join(args.out, "holdout_panel.parquet"))
    with open(os.path.join(args.out, "holdout_panel.sha256"), "w") as f:
        f.write(panel_sha + "  holdout_panel.parquet\n")
    stats["panel_sha256"] = panel_sha

    # 7. per-fold check -------------------------------------------------------------
    def fold_stats(d):
        fm = fold_max[d["row"].to_numpy()] if len(d) else np.zeros((0, 5))
        return [{"fold": f, "n_heldout_train": int((fold_of == f).sum()), "rows": len(d),
                 "max": float(fm[:, f].max()) if len(d) else 0.0,
                 "p99_9": float(np.percentile(fm[:, f], 99.9)) if len(d) else 0.0} for f in range(5)]
    stats["fold_check"] = {"pool_full": fold_stats(full), "holdout_panel": fold_stats(panel)}

    # licences ----------------------------------------------------------------------
    lic = origins.rename(columns={"decision": "origin_decision"}).copy()
    lic["url"] = ["https://www.kaggle.com/datasets/" + s if s.count("/") == 1 else "" for s in lic["source"]]
    lic["pool_licence_strings"] = lic["source"].map(lambda s: " ; ".join(pool_strings.get(s, [])))
    lic["licence_normalised"] = lic["source"].map(lic_map).fillna("")
    lic["rows_in_input"] = lic["source"].map(df["source"].value_counts()).fillna(0).astype(int)
    kf, kc = full["source"].value_counts(), clean["source"].value_counts()
    lic["rows_in_full"] = lic["source"].map(kf).fillna(0).astype(int)
    lic["rows_in_clean"] = lic["source"].map(kc).fillna(0).astype(int)
    lic["rows_in_panel"] = lic["source"].map(panel["source"].value_counts()).fillna(0).astype(int)
    lic = lic[["source", "url", "kaggle_licence", "pool_licence_strings", "licence_normalised", "origin_decision",
               "origin", "origin_evidence", "rows_in_input", "rows_in_full", "rows_in_clean", "rows_in_panel"]]
    lic = lic.sort_values("source", kind="mergesort")
    assert lic["source"].is_unique
    lic.to_csv(os.path.join(args.out, "licences.csv"), index=False)
    stats["licences"] = lic

    # distributions + typography for the report ----------------------------------------
    stats["typography"] = {"train": typography(train), "pool_full": typography(full),
                           "pool_clean": typography(clean), "holdout_panel": typography(panel)}
    stats["counts"] = {n: d["model"].value_counts().to_dict() for n, d in outs.items()}
    stats["rows"] = {n: len(d) for n, d in outs.items()}
    stats["by_licence"] = {n: d["source_license"].value_counts().to_dict() for n, d in outs.items()}
    stats["min_label"] = {n: [int(d["model"].value_counts().reindex(LABELS).fillna(0).min()),
                              str(d["model"].value_counts().reindex(LABELS).fillna(0).idxmin())] for n, d in outs.items()}
    stats["clusters"] = {n: int(d["prompt_cluster"].nunique()) for n, d in outs.items()}
    src_tab = pd.DataFrame({"in": df["source"].value_counts(),
                            "dropped": log["source"].value_counts(),
                            "full": full["source"].value_counts(), "clean": clean["source"].value_counts(),
                            "panel": panel["source"].value_counts()}).fillna(0).astype(int)
    stats["by_source"] = src_tab
    kimi = df[df["kimi_row"]].copy()
    kimi["r"] = kimi["kimi_reason"]
    tab = kimi.groupby("r").agg(rows_in=("id", "size"))
    tab["kept_full"] = full[full["kimi_row"]].groupby("kimi_reason").size()
    tab["kept_clean"] = clean[clean["kimi_row"]].groupby("kimi_reason").size()
    tab["panel"] = panel[panel["kimi_row"]].groupby("kimi_reason").size()
    tab["weight_x"] = [KIMI_WEIGHTS.get(r, KIMI_WEIGHT_OTHER) if not args.kimi_keep else float("nan") for r in tab.index]
    t = typography(kimi.assign(model=kimi["r"]))
    for col in ("emdash", "curly", "parens", "semicolon", "mean_words"):
        tab[col] = pd.Series({k: v[col] for k, v in t.items()})
    tab["curly"] = tab["curly"]
    tab = tab.fillna({"kept_full": 0, "kept_clean": 0, "panel": 0})
    for c in ("kept_full", "kept_clean", "panel"):
        tab[c] = tab[c].astype(int)
    tab = tab.sort_values("rows_in", ascending=False)
    stats["kimi_by_reasoning"] = tab
    stats["kimi_train_typography"] = typography(train[train["model"] == "kimi-k3"]).get("kimi-k3", {})
    stats["kimi_kept"] = {"full": int(full["kimi_row"].sum()), "clean": int(clean["kimi_row"].sum()),
                          "panel": int(panel["kimi_row"].sum())}

    # run-info (not in manifest: timings vary) ------------------------------------------
    own, kids = peak_ram_gb(workers_gb)
    stats["runtime_s"] = {"load": t_load - t0, "similarity": t_sim - t_load, "select_write": t_sel - t_sim,
                          "total": time.time() - t0}
    stats["peak_ram_gb"] = {"main": own, "workers_total_rss": kids, "upper_bound_sum": own + kids}

    # manifest ------------------------------------------------------------------------
    files = sorted(os.listdir(args.out))
    files = [f for f in files if f not in ("manifest.json", "run_info.json")]
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({f: sha256_file(os.path.join(args.out, f)) for f in files}, f, indent=2, sort_keys=True)
    return stats


def typography(d: pd.DataFrame) -> dict:
    g = d.groupby("model")["text"]
    nw = d["text"].str.split().str.len()
    rows = {}
    for m, s in g:
        rows[m] = {
            "n": len(s),
            "emdash": s.str.contains("—", regex=False).mean(),
            "curly": s.str.contains("[‘’“”]").mean(),
            "parens": s.str.contains(r"[()]").mean(),
            "semicolon": s.str.contains(";", regex=False).mean(),
            "mean_words": nw[s.index].mean(),
        }
    return rows


def parse(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pool.build")
    ap.add_argument("--data-dir", required=True, help="dir with train/ pool/ claude/ prompts/ subdirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report-dir", default=os.path.join(os.path.dirname(__file__)))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--near-dup-thr", type=float, default=0.8)
    ap.add_argument("--prompt-thr", type=float, default=0.3)
    ap.add_argument("--passage-thr", type=float, default=0.3)
    ap.add_argument("--kimi-keep", default=None,
                    help="strict override: comma list of kimi-k3 gen_reasoning values to keep (unknown always kept), "
                         "others dropped, e.g. high. Default: keep all, weight by reasoning setting")
    ap.add_argument("--panel-clusters", type=int, default=400)
    ap.add_argument("--panel-per-label", type=int, default=200)
    ap.add_argument("--origins", default=os.path.join(os.path.dirname(__file__), "origins.csv"),
                    help="per-source origin review; sources not listed are removed as unconfirmed")
    ap.add_argument("--accept-readme-licence", action="store_true",
                    help="treat 'CC BY 4.0 (stated in README)' rows as CC BY for the clean variant")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    stats = run(args)
    from .report import write_report
    write_report(stats, args.report_dir, args.out)
    with open(os.path.join(args.out, "run_info.json"), "w") as f:
        json.dump({"runtime_s": stats["runtime_s"], "peak_ram_gb": stats["peak_ram_gb"]}, f, indent=2)
    print("rows:", stats["rows"], "removal_fraction: %.4f" % stats["removal_fraction"])


if __name__ == "__main__":
    main()
