# Specialist kernels (PRI-16)

`triangle_specialist/` (`pbirring/ntl-sp-triangle`) and `claude5_specialist/` (`pbirring/ntl-sp-claude5`), hold the same trainer; only the baked-in group differs. Qwen3-4B-Base LoRA (r16, own implementation, no peft needed) plus a linear head, 3 or 5 classes, passage text only, trained on `pool_clean` only (cap 3,000 rows per class, balanced weights, dev split by prompt cluster). Single XLA device, fixed shapes (max_len 384). Wall guard 75 min of training then scoring, pilot cap 1.5 TPU h.

Outputs (`/kaggle/working`): `train_log.txt` (timestamped, per-10-step loss and elapsed), `metrics.json` (status started/complete/failed, sec/step, scoring time), `sp_scores_train.parquet` (id + `sp_<label>` log-probs for all 2,699 train rows), `sp_scores_panel.parquet` (5,402-row holdout panel, group rows only, for A5), `metrics.json`, `adapter.pt`.

CPU smoke (no downloads, tiny random Qwen3): `SMOKE=1 GROUP=triangle OUT=/tmp/smoke python kernels/specialist_train.py` (needs torch and transformers). The TPU path (torch_xla) is untested until the first session.

## Inputs (all private or public, internet off)

| Input | Kind | Owner/slug |
|---|---|---|
| PRI-12 pool (pool_clean, holdout panel) | dataset, **private** | `pbirring/ntl-pri12-pool` |
| Competition data (train.csv) | competition | `name-that-llm` |
| Qwen3-4B-Base | model | `qwen-lm/qwen-3/Transformers/4b-base/1` |

## Running the kernels

Kernels: `pbirring/ntl-sp-triangle` and `pbirring/ntl-sp-claude5` (private, internet off, TPU v5e-8). Inputs: dataset `pbirring/ntl-pri12-pool`, competition `name-that-llm`, model `qwen-lm/qwen-3/Transformers/4b-base/1`.

1. Before a session: `kaggle quota` (keep the team's TPU use under 16 of 20 h per week, no Saturday UTC, max 2 experiments per day) and a PRI-28 comment (purpose, expected duration). Run once the plan owner has agreed.
2. `kaggle kernels push -p kernels/<triangle|claude5>_specialist --accelerator TpuV5E8`, then `kaggle kernels status pbirring/ntl-sp-<triangle|claude5>`.
3. Expected 45 to 75 min, wall guard stops training at 75 min (pilot cap 1.5 TPU h).
4. Outputs: `kaggle kernels output pbirring/ntl-sp-<group> -p out/ --file-pattern 'train_log.txt|metrics.json|sp_scores_.*\.parquet|adapter\.pt'`. `metrics.json` is written at start and again at the end (`status` training_started, complete or failed).
5. Evaluate on CPU: `python scripts/step0_group_confusion.py train.csv stack_oof.npz STORE`, then `python scripts/eval_triangle_rerank.py STORE proxy_stack out/sp_scores_train.parquet res.json <glm_triangle|claude_5way>`. A2 kills the specialist if default dBA is under +0.003 or the within-group BA gain is under +2 pts.
6. Closing PRI-28 comment with the quota after the session and the A2 verdict.

Notes: kernels are notebooks (`kernel_type: notebook`); regenerate them with `python scripts/build_specialist_notebooks.py` after editing `specialist_train.py`. `kaggle kernels push --no-run` saves a version and runs only Kaggle's notebook-to-HTML conversion (about 10 s, 0 TPU hours); check its `.log` for conversion errors before a real launch.
