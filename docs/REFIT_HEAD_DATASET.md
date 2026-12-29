# Refit head dataset (export contract for the PRI-13 worker)

Loaded by `refit_submit/refit_head_rt.py` (`load_rows`, `preflight`) in `kaggle_refit_submit/`.

- Kaggle dataset slug: `pbirring/ntl-refit-head` (private). Mount search order: `/kaggle/input/datasets/pbirring/ntl-refit-head`, `/kaggle/input/ntl-refit-head`, then any folder under `/kaggle/input` holding `refit_head_meta.json`.
- Files, at the dataset root:

| File | Content |
|---|---|
| `refit_rows.npz` | `ids`: str (n,), unique, source-qualified pool ids, never test ids; `X`: float64 (n, 115), finite, the matrix the fork's head would be fed (`queue_*.npz` `X`); `y`: int64 (n,), index into the 18 sorted labels. Saved with `np.savez`, no pickles. |
| `refit_head_meta.json` | `format` = `"ntl-refit-head-v1"`, `n_rows` = n, `n_features` = 115, `labels` = the 18 labels in sorted order (train.csv), `rows_sha256` (see below), optional `sessions`, `class_counts`, `include_panel`. |

- `rows_sha256` = sha256 over `"\n".join(ids)`, then `X` as little-endian float64 bytes, then `y` as little-endian int64 bytes (`refit_head_rt.rows_sha256`).
- Rows: pool rows only, from all refit sessions (s1 and s2), each id once. The 2,000 panel rows are excluded and `--include-panel` is not used (decision for the first submission).
- Produce it with `python tools/build_head_dataset.py --queues <s1 out> <s2 out> --rows-meta rows_meta.csv --train-csv train.csv --out refit_head_dataset/`; it validates the round trip with the same loader the kernel uses. Upload the folder contents as the dataset root.
- First submission keeps Kimi: `DROP_KIMI = False` (the default in the notebook).
