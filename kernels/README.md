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

## Single-T4 variant (`triangle_specialist_gpu`, kernel `pbirring/ntl-sp-triangle-gpu`)

Fallback when the TPU queue does not start. Same trainer and outputs (`train_log.txt`, early `metrics.json`, `sp_scores_*.parquet`, `adapter.pt`) and the same evaluator; the TPU notebooks only gain a CPU/GPU device fallback and are otherwise unchanged (the XLA branch is untouched; dynamic padding and the fp16 loss scaler are active only off-TPU).

- Settings baked into the notebook: fp16 frozen weights (T4 has no bf16), LoRA params in fp32 with a GradScaler, gradient checkpointing, micro batch 4 x accumulation 8 (effective 32, as on TPU), `CAP=2000` rows per class, `MAX_LEN=320`, dynamic padding per batch, training wall guard 150 min (`MAX_TRAIN_S=9000`; the first pilot ran at 17.3 s/step on the T4, so the full 356 steps need about 103 min of training, and the earlier 70 min guard stopped it at step 225).
- Memory estimate (16 GB T4): weights 4.0 B params x 2 B = 8.0 GB; LoRA r16 on all linears about 33 M params, fp32 weights + grads + Adam about 0.5 GB; checkpointed activations at batch 4 x 320 about 0.3 GB plus about 0.5 GB recompute peak; CUDA context and fragmentation about 1.5 GB. Total about 11 to 12 GB, so 4-bit loading (and bitsandbytes) is not needed.
- Runtime estimate: about 3 x forward FLOPs per token (forward, recompute, activation grads) = 24 GFLOP/token; 6,000 rows x 2 epochs x about 200 real tokens = 2.4 M tokens, about 6e16 FLOP; at 15 to 20 TFLOP/s effective fp16 on a T4 that is about 50 to 65 min, plus about 5 min model load and about 8 min scoring (about 4,000 passages, forward only). Expect 65 to 80 min in total; the guard stops training at 70 min after notebook start, so the session ends within about 1.5 h. The cosine schedule is by planned steps, so a guard stop leaves the learning rate unfinished.
- Launch: `kaggle kernels push -p kernels/triangle_specialist_gpu --accelerator NvidiaTeslaT4` (a Kaggle T4 session may expose 2 GPUs; the notebook uses `cuda:0` only and the session is billed by wall time). Counts against the weekly GPU quota (stop line 24 h of 30), not the TPU quota. Outputs download and evaluation steps are the same as above with kernel `pbirring/ntl-sp-triangle-gpu`.

Expect the first one to two optimizer steps on the TPU to take a few minutes: `mark_step` runs inside the micro-batch loop and after the optimizer step, so about three XLA graphs compile before the seconds-per-step figure in `train_log.txt` settles. Judge speed from later steps.
