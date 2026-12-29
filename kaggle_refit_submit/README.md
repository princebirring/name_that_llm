# Kaggle submission kernel: G0 fork + PRI-13 refit head

`pbirring/ntl-refit-submit` (private, 2xT4, internet off). Generated from `kaggle_fork/ntl_fork_who_wrote_it.ipynb` by `python tools/build_refit_submit_notebook.py`; every edit is an exact-anchor replacement that aborts if the fork text moved. Diff against the fork: flags in cell 1, one new cell 2 (head runtime + fail-fast dataset check), the `predict_pb115` wrapper in the `v1_stage.py` cell, and two lines in the big run cell (copy `refit_head_rt.py`, pass two env vars to the V1 subprocess). Nothing else changes, so inputs, I/O paths and the 9 h structure are G0's:

- reads `/kaggle/input/competitions/name-that-llm/test.csv` (and `train.csv`), writes `/kaggle/working/submission.parquet`, columns `id`, `model`.
- runtime: G0 profile 20,161 s (5.6 h at 4,000 rows). See the v2 section below for what the refit variant adds and the wall-clock guards.

## Flags (cell 1)

| Flag | Default | Effect |
|---|---|---|
| `USE_REFIT_HEAD` | `True` | `False` = shipped PB115 head, the unchanged G0 notebook |
| `DROP_KIMI` | `True` (v2) | `True` sets `USE_KIMI = False`: the fork's own disabled path (no Kimi vote, no Kimi GLM-reference cache). `False` keeps Kimi (v1) |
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

## v2: runtime guards (after submission 60643498 exceeded the runtime cap)

Run-time added by the refit variant, measured locally on the real dataset: dataset load and checksum 0.03 s; head fit on 2,699 + 8,845 rows 44 s against 31 s for the shipped head (+14 s on a laptop CPU, expect under a minute on Kaggle); the start-up check took 15 s in the v1 kernel log (including reading `train.csv` ids). v2 also stops searching all of `/kaggle/input` when the dataset is found at its normal mount. These do not explain a failed run.

What the v1 kernel log does show (3-row preview run, same notebook): model loads were far slower than in the G0 and PRI-11 runs, Phi-4 967 s against 88 s, Qwen3-14B 1,309 s against 93 s, Mistral 3,120 s against 331 s, so the preview alone took 5,596 s against 689 s. The notebook is IO-bound on those loads, and the GLM and Kimi stages read 433 GB and 162 GB per pass, so a slow storage host can push the full run past 9 h whatever the code does. The cause on the hidden-set run itself is not visible from the interactive log.

Changes in v2:
- `DROP_KIMI = True` by default: removes the Kimi stage (3,603 s of the 20,161 s profile). It is a late vote on close calls; its effect on accuracy is unmeasured and bounded at about +-1.5 points (`docs/KIMI_DROP.md`).
- Clock guards, same code as PR #12's `_stage_guard` (read-only reference, `tools/runtime_patch.py`): a stage whose start is later than its limit is skipped and the already computed predictions stay in `submission.parquet`. The file is written by the base ensemble and replaced only after a stage succeeds.
- The GLM pass runs under a wall-clock limit (`_run_limited`): on expiry its process group (reader and `ntl-segrun`) is killed and the fork's own fallback keeps the base predictions.
- Thresholds, sized so the whole notebook stays below 7.5 h when the stage times of the 4,000-row profile are 1.3 times longer (the G0 hidden run took at most 7 h 18 min against 5.6 h in the profile):

| Stage (profile seconds at 4,000 rows) | Latest start | Check: latest start + 1.3 x seconds + later stages (358 s x 1.3) |
|---|---|---|
| bicl members (phi4 919, q14 914, mistral 1,766), fork flag `--bicl_latest_start_h` | 3.5 h (fork default 5.6 h; they normally start at about 1.5 to 2.5 h, and the 3,920 s native reader still follows) | n/a |
| GLM/flash pass (5,016) | 5.3 h, and a limit of min(8,400 s, 7.5 h - 900 s - elapsed) | 7.2 h |
| Kimi (3,603), only if switched on | 5.9 h | 7.3 h |
| class-LM (250) | 7.2 h | 7.4 h |
| ATLAS and cross-family (104) | 7.3 h | 7.4 h |
| final style revision (seconds) | 7.6 h | n/a, an hour of the 9 h cap left |

Each limit can be overridden with `NTL_<STAGE>_LATEST_START_H` (stages `glm`, `kimi`, `clm`, `atlas`, `revise`). The base ensemble itself (r27, DeBERTa, the three bicl readers, the native reader, about 3.1 h at 4,000 rows) has no guard beyond the bicl one; on a slow-storage host it can still run long, so the guards cut the optional work and not the base.
