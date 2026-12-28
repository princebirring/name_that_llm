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

## Run as Vivek (Claude 5-way pilot)

1. Prince shares `pbirring/ntl-pri12-pool` with Vivek's Kaggle user (dataset page, Settings, Sharing). Vivek must also have joined the competition on his account.
2. Check quota: `kaggle quota` (TPU used should be well under 16 h of 20; stop rule is 80%). Log it on PRI-28 with the account name before starting. No Saturday UTC runs, max 2 experiments per day.
3. In `kernels/claude5_specialist/kernel-metadata.json` replace `VIVEK_KAGGLE_USERNAME` with Vivek's Kaggle username.
4. `kaggle kernels push -p kernels/claude5_specialist --accelerator TpuV5E8` (private, internet off). Check with `kaggle kernels status <user>/ntl-sp-claude5`.
5. Expected runtime about 45 to 75 min (about 14,400 training rows incl. 5 classes at 3k cap, 2 epochs, plus scoring about 8,000 passages); guard stops training at 75 min. Budget at most 1.5 TPU h.
6. Download outputs only: `kaggle kernels output <user>/ntl-sp-claude5 -p out/ --file-pattern 'train_log.txt|metrics.json|sp_scores_.*\.parquet|adapter\.pt'`.
7. Evaluate on CPU: write `proxy_stack` with `scripts/step0_group_confusion.py`, then `python scripts/eval_triangle_rerank.py STORE proxy_stack out/sp_scores_train.parquet res.json claude_5way`.
8. Log the closing numbers (A2 verdict, TPU hours used) on PRI-28 and PRI-16.
