# Kaggle submission kernel: G0 fork + PRI-13 refit head

`pbirring/ntl-refit-submit` (private, 2xT4, internet off). Generated from `kaggle_fork/ntl_fork_who_wrote_it.ipynb` by `python tools/build_refit_submit_notebook.py`; every edit is an exact-anchor replacement that aborts if the fork text moved. Diff against the fork: flags in cell 1, one new cell 2 (head runtime + fail-fast dataset check), the `predict_pb115` wrapper in the `v1_stage.py` cell, and two lines in the big run cell (copy `refit_head_rt.py`, pass two env vars to the V1 subprocess). Nothing else changes, so inputs, I/O paths and the 9 h structure are G0's:

- reads `/kaggle/input/competitions/name-that-llm/test.csv` (and `train.csv`), writes `/kaggle/working/submission.parquet`, columns `id`, `model`.
- runtime: G0 profile 20,161 s (5.6 h). The refit head adds one LR + 3 LightGBM fit on about 12.7k rows instead of 2.7k: 27 s on a laptop CPU (22 s for 2.7k rows there), expect under 2 min on Kaggle. `DROP_KIMI = True` removes the 3,603 s Kimi stage (see `docs/KIMI_DROP.md`; not yet shown to be loss-free).

## Flags (cell 1)

| Flag | Default | Effect |
|---|---|---|
| `USE_REFIT_HEAD` | `True` | `False` = shipped PB115 head, the unchanged G0 notebook |
| `DROP_KIMI` | `False` | `True` sets `USE_KIMI = False`: the fork's own disabled path (no Kimi vote, no Kimi GLM-reference cache) |
| `REFIT_HEAD_DIR` | `""` | folder with the head dataset; empty = search `/kaggle/input` |

## The head dataset

Kaggle dataset `pbirring/ntl-refit-head` (private; the slug is set in `kernel-metadata.json` and in the mount candidates of `refit_head_rt.py`; export contract in `docs/REFIT_HEAD_DATASET.md`):

| File | Content |
|---|---|
| `refit_rows.npz` | `ids` (str), `X` (n, 115) float64 = the matrix the fork's head would be fed, `y` (n,) label index in sorted-label order |
| `refit_head_meta.json` | format `ntl-refit-head-v1`, `n_rows`, 18 sorted `labels`, `rows_sha256`, `sessions` |

Build it from the refit session outputs (`queue_*.npz` of PR #13, plus its `rows_meta.csv`):

```
python tools/build_head_dataset.py --queues <session1 out> <session2 out> --rows-meta rows_meta.csv --train-csv train.csv --out refit_head_dataset/
```

Panel rows: the 2,000 `panel` rows (evaluation holdout, never fitted on in PR #13) are excluded, so "all rows the refit sessions produced" means all pool rows. `--include-panel` exists but is not used for the first submission.

How it trains: `refit_head_rt.predict_with_fallback` calls the fork's own `predict_pb115` (LR C=0.025, 3 LightGBM seeds, 0.55/0.45) on the 2,699 train rows stacked with the pool rows. No hyperparameter is re-implemented, so this is exactly candidate B of the PR #13 replay (train + pool) and only the training set differs. A training step from rows is used instead of pickled weights so the head cannot break on a scikit-learn/LightGBM version difference between the refit sessions and this kernel.

Safeguards:
- cell 2 runs before any model loads and stops the run if the dataset is missing, the label order differs, `rows_sha256` fails, or any pool id is a test id.
- if the head step still fails at the end, it falls back to the shipped head, prints `REFIT HEAD FALLBACK`, and records it. After the run open `/kaggle/working/refit_head_report.json`: `"used": true` means the leaderboard score is the refit head's.

## Checks

- `tests/test_refit_submit.py`: diff against the fork is limited to the documented cells; every code cell parses; the flag switch; I/O paths and metadata (internet off, same inputs plus the one dataset); the shipped path equals the unpatched head; the refit path equals the shipped head fitted on train + pool rows and differs from train-only; missing dataset falls back; dataset guards; panel exclusion; submission schema.
- `python tools/check_submission_schema.py submission.parquet test.csv train.csv` after a real run: fields `[id: string, model: string]` as in the shipped G0 file, no stored index, ids equal to the test ids in order, labels within the 18.

Not tested offline (needs the GPU run): the full 5.6 h pipeline; this kernel has not been pushed or run.

## Push

```
~/tools/kaggle-venv/bin/kaggle kernels push -p kaggle_refit_submit
```
once the dataset exists. This PR does not push or run the kernel.
