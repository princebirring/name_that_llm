"""Render pool/report.md and pool/licences.csv (aggregate numbers only, no train text)."""
from __future__ import annotations

import os

import pandas as pd

from .config import LABELS, REASONS


def md_table(df: pd.DataFrame, index=True, digits=3) -> str:
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    kinds = [d[c].dtype.kind for c in d.columns]
    for row in d.itertuples(index=False):
        cells = []
        for v, k in zip(row, kinds):
            if k in "iu":
                cells.append(f"{int(v):,}")
            elif k == "f" and v != v:
                cells.append("")
            elif k == "f":
                cells.append(f"{v:.{digits}f}" if abs(v) < 10 else f"{v:,.1f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(s: dict, report_dir: str, out_dir: str) -> None:
    os.makedirs(report_dir, exist_ok=True)
    a = s["args"]
    L = []
    w = L.append
    w("# Pool build report (PRI-12)\n")
    w("Aggregate numbers only; no train text. Regenerate with "
      f"`python -m pool.build --data-dir <dir> --out <dir> --seed {a['seed']}`.\n")
    w("## Headline\n")
    w(f"- Rows in: {s['rows_in']:,} (Open Pool {s['rows_in_pool']:,} + Claude-24k new rows "
      f"{s['rows_in'] - s['rows_in_pool']:,}; {s['claude_already_in_pool']:,} Claude rows already in the pool were skipped).")
    w(f"- Rows surviving steps 2-3: {s['rows_out']:,}. **Total removal fraction: {s['removal_fraction']:.2%}**"
      + (" ⚠️ above the 15% flag level." if s["removal_fraction"] > 0.15 else " (below the 15% flag level)."))
    for k, v in s["rows"].items():
        w(f"- `{k}`: {v:,} rows")
    w(f"- Holdout panel: {s['panel_clusters']} prompt clusters, sha256 `{s['panel_sha256']}`.")
    rt, ram = s["runtime_s"], s["peak_ram_gb"]
    w(f"- Runtime {rt['total']/60:.1f} min (load {rt['load']/60:.1f}, similarity {rt['similarity']/60:.1f}, "
      f"select + write {rt['select_write']/60:.1f}). Peak RAM: main process {ram['main']:.2f} GB, "
      f"worker processes {ram['workers_total_rss']:.2f} GB resident in total at the end of the similarity pass (jobs={a['jobs']}); sum {ram['upper_bound_sum']:.2f} GB.\n")
    w("## Input columns\n")
    w("Open Pool v23 (`ntl_open_pool.parquet`): " + ", ".join(f"`{c}`" for c in s["columns"]["pool"]) + ".\n")
    w("Claude-24k (`claude_generations.parquet`): " + ", ".join(f"`{c}`" for c in s["columns"]["claude"]) + ".\n")
    w("Used: weight = pool `w` (Claude additions 1.0; kimi-k3 multiplied by reasoning setting: high x1.0, default/off x0.5, all others incl. unknown x0.25; nothing dropped for reasoning alone unless `--kimi-keep` is given); prompt = `prompt_canon` + "
      "`prompts.parquet:prompt_text` (Claude: `prompt`). Claude replays are marked by `prompt_type == "
      "train_prompt_replay`.\n")
    w("## Exclusions by reason\n")
    w("First-match-wins in the order shown. `standalone` = rows the rule would remove on its own.\n")
    tab = pd.DataFrame({"removed (marginal)": pd.Series(s["marginal"]), "standalone": pd.Series(s["standalone"])})
    tab = tab.reindex(REASONS).fillna(0).astype(int)
    tab["% of rows in"] = tab["removed (marginal)"] / s["rows_in"] * 100
    w(md_table(tab.rename_axis("reason")) + "\n")
    w("### Threshold sweep (rows with max cosine >= t, before precedence)\n")
    w(md_table(pd.DataFrame({"rows": s["removed_by_threshold"]}).rename_axis("rule")) + "\n")
    w(f"Active thresholds: near-duplicate {s['thresholds']['near_dup']}, prompt {s['thresholds']['prompt']}, "
      f"passage {s['thresholds']['passage']} (CLI flags). Rows with prompt text: {s['prompt_text_rows']:,}. "
      "Similarity = mean of word 1-2 and char 3-5 TF-IDF cosines (idf from the reference set).\n")
    w("### By label\n")
    bl = pd.DataFrame(s["excl_by_reason_label"]).reindex(LABELS).fillna(0).astype(int)
    bl.insert(0, "rows in", pd.Series(s["in_by_label"]).reindex(LABELS).fillna(0).astype(int))
    w(md_table(bl.rename_axis("label")) + "\n")
    w("### By source (rows in / dropped / kept)\n")
    bs = s["by_source"].sort_values("in", ascending=False)
    w(md_table(bs.rename_axis("source")) + "\n")
    w("## Per-label counts\n")
    cnt = pd.DataFrame({k: pd.Series(v) for k, v in s["counts"].items()}).reindex(LABELS).fillna(0).astype(int)
    w(md_table(cnt.rename_axis("label")) + "\n")
    kk = s["kimi_kept"]
    w("### kimi-k3 by reasoning setting\n")
    w(f"Kimi rows kept: full {kk['full']:,}, clean {kk['clean']:,}, panel {kk['panel']:,}. Weights multiply the pool's `w`; "
      "the panel takes only `high` and `default` kimi rows. Typography columns are the share of rows with the feature "
      "(mean words for the last), over all input rows of that setting, compared with train kimi-k3.\n")
    kt = s["kimi_by_reasoning"].copy()
    w(md_table(kt.rename_axis("gen_reasoning")) + "\n")
    tr = s["kimi_train_typography"]
    w(f"Train kimi-k3 ({tr.get('n', 0)} rows): em dash {tr.get('emdash', 0):.3f}, curly quotes {tr.get('curly', 0):.3f}, "
      f"parentheses {tr.get('parens', 0):.3f}, semicolons {tr.get('semicolon', 0):.3f}, mean words {tr.get('mean_words', 0):.1f}.\n")
    w("## Typography vs train\n")
    w("Share of rows containing the feature (mean words for the last table).\n")
    names = {"emdash": "em dash —", "curly": "curly quotes", "parens": "parentheses", "semicolon": "semicolons",
             "mean_words": "mean words"}
    for key, title in names.items():
        t = pd.DataFrame({v: {m: r[key] for m, r in d.items()} for v, d in s["typography"].items()}).reindex(LABELS)
        w(f"### {title}\n")
        w(md_table(t.rename_axis("label")) + "\n")
    w("## Per-fold check (5-fold StratifiedGroupKFold on train `prompt_id`, seed 42)\n")
    w("Max and 99.9th-percentile of each pool row's max cosine to the fold's held-out train passages. Must be < 0.3.\n")
    for name, rows in s["fold_check"].items():
        w(f"**{name}**\n")
        w(md_table(pd.DataFrame(rows), index=False, digits=5) + "\n")
    ok = all(r["max"] < a["passage_thr"] for rows in s["fold_check"].values() for r in rows)
    w(f"All fold maxima < {a['passage_thr']}: **{ok}**.\n")
    w("## Notes\n")
    w("- `text` is stored as in the source; matching uses NFKC + casefold + alnum-only normalisation.")
    w("- Licences: see `licences.csv`. `clean` = CC0 / CC BY / CC BY-SA / MIT / Apache-2.0 and not "
      "`flag_kb_proxy_after_ruling`; unknown or README-only licences are excluded from clean.")
    with open(os.path.join(report_dir, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    s["licences"].to_csv(os.path.join(report_dir, "licences.csv"), index=False)
