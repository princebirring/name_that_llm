# Specialist kernels (PRI-16)

`triangle_specialist/` (Prince's account, `pbirring/ntl-sp-triangle`) and `claude5_specialist/` (Vivek's account) hold the same `train.py`; only the baked-in group differs. Qwen3-4B-Base LoRA (r16, own implementation, no peft needed) plus a linear head, 3 or 5 classes, passage text only, trained on `pool_clean` only (cap 3,000 rows per class, balanced weights, dev split by prompt cluster). Single XLA device, fixed shapes (max_len 384). Wall guard 75 min of training then scoring, pilot cap 1.5 TPU h.

Outputs (`/kaggle/working`): `train_log.txt` (timestamped, per-10-step loss and elapsed), `metrics.json` (status started/complete/failed, sec/step, scoring time), `sp_scores_train.parquet` (id + `sp_<label>` log-probs for all 2,699 train rows), `sp_scores_panel.parquet` (5,402-row holdout panel, group rows only, for A5), `metrics.json`, `adapter.pt`.

CPU smoke (no downloads, tiny random Qwen3): `SMOKE=1 OUT=/tmp/smoke python kernels/triangle_specialist/train.py` (needs torch and transformers). The TPU path (torch_xla) is untested until the first session.

## Inputs (all private or public, internet off)

| Input | Kind | Owner/slug |
|---|---|---|
| PRI-12 pool (pool_clean, holdout panel) | dataset, **private** | `pbirring/ntl-pri12-pool` |
| Competition data (train.csv) | competition | `name-that-llm` |
| Qwen3-4B-Base | model | `qwen-lm/qwen-3/Transformers/4b-base/1` |

## Run as Vivek (Claude 5-way pilot, account `vik1990`)

Kernel: `vik1990/ntl-sp-claude5` (private, internet off, TPU v5e-8). Same `train.py` as the triangle kernel, so it writes `train_log.txt` and an early `metrics.json` (status `training_started`, then `complete` or `failed`) exactly as the triangle kernel does.

Inputs (already written in `kernel-metadata.json`): dataset `pbirring/ntl-pri12-pool` (private, shared with `vik1990`), competition `name-that-llm` (Vivek must have joined it on his account), model `qwen-lm/qwen-3/Transformers/4b-base/1`.

1. Quota: `kaggle quota` (TPU used must be under 16 h of 20, the 80% stop rule; no run on Saturday UTC; max 2 experiments per day). Post the reading on PRI-28 (account `vik1990`, purpose, expected duration) before starting.
2. `git pull` this branch, then `kaggle kernels push -p kernels/claude5_specialist --accelerator TpuV5E8`.
3. `kaggle kernels status vik1990/ntl-sp-claude5` until `COMPLETE` (or `ERROR`, then see step 5).
4. Expected runtime: about 45 to 75 min in total (14,276 training rows, 2 epochs, then scoring about 5,000 passages: 2,699 train rows, 1,612 holdout-panel group rows, 724 dev rows). The wall guard stops training at 75 min, so the run cannot exceed about 1.5 TPU h plus start-up.
5. Download the small outputs only: `kaggle kernels output vik1990/ntl-sp-claude5 -p out/ --file-pattern 'train_log.txt|metrics.json|sp_scores_.*\.parquet|adapter\.pt'`. If the run failed, `metrics.json` has `status: failed` and the error, and `train_log.txt` has the traceback.
6. Hand back (all three):
   - Paste `out/metrics.json` into a PR #15 comment (fields that matter: `status`, `steps_done` / `steps_planned`, `stopped_by_guard`, `final_loss`, `train_loop_s`, `score_train_rows_s`, `dev_acc`, `panel_within_group_ba`, `train_within_group_ba_specialist_alone`) plus the last 15 lines of `train_log.txt`, and the TPU hours the quota page shows after the run.
   - Upload the outputs as a private dataset shared with `pbirring`: copy `sp_scores_train.parquet`, `sp_scores_panel.parquet`, `metrics.json`, `train_log.txt`, `adapter.pt` into a folder, add a `dataset-metadata.json` with id `vik1990/ntl-sp-claude5-out`, then `kaggle datasets create -p <folder>`, and share it with `pbirring`.
   - Post the closing quota reading on PRI-28 (account `vik1990`).
7. Prince or a bot then evaluates on CPU: `python scripts/step0_group_confusion.py train.csv stack_oof.npz STORE` (writes `proxy_stack`), then `python scripts/eval_triangle_rerank.py STORE proxy_stack out/sp_scores_train.parquet res.json claude_5way` (A1 to A4; A2 kills the specialist if default dBA is under +0.003 or within-group BA gain under +2 pts).
