# Offline submission template and 9 h profiling harness (PRI-11)

Stacked on PR #8 (the fork of the 0.769 notebook). Nothing in `kaggle_fork/` is edited.

## What is here

| Path | Purpose |
|---|---|
| `ntl_harness/inputs.py` | `Member(name, candidates, files)`: resolve each input over several mount layouts and globs, check required files and sizes, log every `LOADED`, raise one `MissingInputError` listing every missing input and every path tried |
| `ntl_harness/runner.py` | `run(specs)`: resolves all inputs first (no compute if one is missing), runs each member under the profiler, blends probabilities, writes `submission.parquet`, validates it, deletes it if invalid |
| `ntl_harness/profile.py` | `StageProfiler` (wall time, peak RAM of the process tree, peak VRAM per GPU, MiB read, per stage) and `Timeline` (background sampler for a notebook we do not edit stage by stage) |
| `ntl_harness/budget.py` | extrapolate a profile to 4,000 rows and print the 9 h budget table |
| `ntl_harness/scale.py` | repeat/augment `test.csv` to N rows with unique ids, for scale rehearsals |
| `ntl_harness/kaggle_log.py` | read per-stage seconds, throughput and GPU memory out of a Kaggle kernel log; stage windows for the timeline |
| `ntl_harness/validate.py` | columns, no nulls, no duplicate ids, ids equal to test ids in order, labels within the 18 names |
| `ntl_harness/members.py` | `char_nb`, a CPU placeholder member (hashed char n-gram naive Bayes) that exercises the template |
| `kaggle_template/` | the generated template notebook and `kernel-metadata.json` (internet off, CPU, competition attached) |
| `tools/build_template_notebook.py` | regenerates the notebook, embedding the harness with `%%writefile` (a test fails if it is stale) |
| `tools/instrument_fork.py` | writes an instrumented copy of the fork notebook (first cell starts the `Timeline`, last cell stops it) |

Commands (`python -m ntl_harness ...`): `run [--rows N]`, `report profile.json`, `log KERNEL_LOG.json`.

To add a real member: `Spec(Member("glm", ["models/x/glm/pytorch/p1/1", "glm"], {"config.json": None}), predict, weight, load)`, where `predict(ctx)` returns an `(n_test, 18)` array in `ctx.labels` order. Rehearse the 9 h budget with `REHEARSE_ROWS = 4000` in the last cell; that run writes only under `/kaggle/working/rehearsal/`. It is for profiling kernels only: it repeats the full load and inference pass after `submission.parquet` is written (about 5.6 h on the fork), so leave it `None` in a real submission kernel to stay inside the 9 h limit.

Telemetry modes: RAM is the process tree and reads are system-wide only when `psutil` is installed. Without it the harness prints a warning and records `telemetry_modes` in `profile.json`; RAM and reads then cover this process only and under-report subprocess stages. If a member fails, `profile.json` and `budget.md` are still written with the stages that ran (`partial: true`).

Offline: the template needs no pip install and no download. Input paths come from `NTL_INPUT_ROOT` (default `/kaggle/input`); the output folder from `NTL_WORKING_DIR` (default `/kaggle/working`). For the PRI-12 public pool use a glob, for example `["datasets/*/ntl-pri12-pool", "ntl-pri12-pool"]`.

## Acceptance evidence

1. Offline end to end: private kernel `pbirring/ntl-offline-template` (internet off, CPU, competition attached only), version 2, COMPLETE. It resolved the competition at `/kaggle/input/competitions/name-that-llm`, wrote `/kaggle/working/submission.parquet` (3 preview rows, validated), then rehearsed 4,000 rows into `rehearsal/`. Version 1 failed because `%%writefile` does not create folders; the template now creates `ntl_harness/` first.
2. Missing-input detection: `tests/test_harness_inputs.py` and `tests/test_harness_runner.py` cover a missing folder, missing file, wrong size, empty file, a glob with no match, both mount layouts, several missing members reported together, no member code running when an input is missing, no `submission.parquet` left behind, and a missing competition folder. `tests/test_template_notebook.py` runs the generated notebook itself and checks it exits non-zero with `MissingInputError`.
3. Profiling report: below. It lists time and memory per stage, with a 4,000-row extrapolation where a measurement allows one.

## Per-stage numbers for the fork (2xT4, internet off, preview mode)

The preview run (3 visible rows) loads each Bi-Cluster reader and smoke-tests it on 53 train rows (8,284 to 8,431 tokens). Two independent runs: G0 (PR #6) and a rerun of an instrumented copy (`pbirring/ntl-fork-profile`, private; same source plus the two Timeline cells). The timeline is committed as `docs/profiles/fork_preview_timeline.jsonl` (10 s samples).

| Stage | Load s (G0 / rerun) | Smoke total s (G0 / rerun) | Smoke tok/s (G0 / rerun) | Peak VRAM GiB, GPU0 / GPU1 (nvidia-smi) | Peak RAM GiB (process tree) |
|---|---|---|---|---|---|
| Setup: inputs, mount check, file writes | n/a | 3.5 / 4.4 (mount check only) | n/a | 0 | 0.4 |
| bicl_phi4 | 88 / 110 | 131 / 155 | 614 / 618 | 14.2 / 14.2 | 25.8 |
| bicl_q14 | 93 / 99 | 120 / 128 | 610 / 603 | 13.9 / 13.1 | 26.0 |
| bicl_mistral (NF4, re-quantized at load) | 331 / 372 | 368 / 414 | 359 / 323 | 9.0 / 7.6 | 20.7 |

Peaks are from the rerun timeline. Model-side GPU memory logged by the notebook (12.7, 12.3 and 7.07/5.82 GiB) is lower than `nvidia-smi` because the latter includes the CUDA context and allocator cache. Notebook total: 689 s in G0, about 750 s in the rerun.

## 9 h budget at 4,000 rows: measured (full stand-in run)

Source: private kernel `pbirring/ntl-fork-profile`, instrumented fork run end to end on a 4,000-row stand-in test (2xT4, internet off), started 2026-12-25 01:44 UTC. Status COMPLETE, 4,000 rows verified, no member failed. Raw data: `docs/profiles/fork_full4000_timeline.jsonl` (10 s samples), per-stage windows and peaks in `docs/profiles/fork_full4000_stages.json`. Stage windows come from the timestamped stdout tee (+-2 s alignment); peaks are the maximum timeline sample inside each window (RAM is the process tree).

| Stage | Wall s | Wall h | Peak RAM GiB | Peak VRAM GiB (GPU0 / GPU1) | Note |
|---|---|---|---|---|---|
| Setup, TF-IDF, Qwen embedding grouping, prefit unpack | 578 | 0.16 | 15.9 | 9.2 / 7.4 | embedding step 504 s |
| r27 (Qwen3.8 27B NF4 + LoRA) | 2,924 | 0.81 | 14.2 | 9.2 / 7.6 | scored 4,000 rows in 2,901 s; load about 66 s |
| DeBERTa encode | 163 | 0.05 | 3.4 | 13.8 / 0.0 | |
| bicl_phi4 | 919 | 0.26 | 22.1 | 14.4 / 14.2 | 772 tok/s, 636,277 tokens, load 83 s |
| bicl_q14 | 914 | 0.25 | 21.8 | 14.0 / 13.4 | 793 tok/s, load 98 s |
| bicl_mistral (NF4) | 1,766 | 0.49 | 16.0 | 9.3 / 7.7 | 452 tok/s, load 318 s |
| Native q8 reader (5 folds) | 3,920 | 1.09 | 14.1 | 9.7 / 9.9 | about 766 s per fold |
| GLM-5.3 / flash streamed readers (int4 + IQ3) | 5,016 | 1.39 | 21.7 | 12.6 / 12.1 | the largest stage; int4 part alone 1,022 s |
| Kimi-K3 layer-by-layer reader | 3,603 | 1.00 | 6.2 | 9.9 / 10.1 | 260 texts read |
| Review passes: sibling and typography 4 s, class-LM 250 s, ATLAS 67 s, cross-family ATLAS and final write 37 s | 358 | 0.10 | 16.6 | 8.8 / 8.8 | |
| **Total notebook time** | **20,161** | **5.60** | **22.1** | **14.4 / 14.2** | 62% of 9 h; margin 3.4 h |

The three readers measured at scale (phi4 + q14 + mistral) take 3,599 s (1.0 h), against the preview extrapolation of 4,330 to 4,600 s: the preview overestimated them by about 20 to 28%. Mistral's real throughput (452 tok/s) was above the smoke value (323 to 359).

Unmeasured or unresolved: the log gives no split inside the GLM stage between the int4 read, the flash reader and the IQ3 pass beyond the int4 figure above; the stage JSON in the tee is truncated, so those sub-stages are unmeasured. The 4,000 rows are a stand-in, not the hidden test, so text-length and cluster-size mix may differ from the hidden test. Queue time and kernel start-up are not in the 20,161 s (the kernel log ends at 20,171 s); the hidden-test rerun in PR #8 (submission 60405465) finished in 7 h 18 min including queue, which is the only end-to-end bound that includes them.

### Memory findings (preview run)

- VRAM: Phi-4 and Qwen3-14B peak at 14.2 and 13.9 GiB on a T4 whose capacity is 15 GiB (about 94%). Anything added next to them (a bigger batch, a second model) risks an out-of-memory failure. Mistral NF4 is at 9.0/7.6 GiB.
- RAM: in the preview run the process-tree peak was 25.8 to 26.0 GiB while the readers loaded. In the full run the peak was 22.1 GiB (bicl_phi4), then 21.8 (q14) and 21.7 (GLM). Kaggle GPU sessions have about 29 GB of RAM (not checked in this run), so the margin is about 7 GiB; do not hold extra copies of weights in host memory.
- Full run VRAM: no out-of-memory retries (r27 and the Qwen embedding step both logged 0 OOM retries / packs halved 0). bicl_phi4 and q14 again sit at 14.0 to 14.4 GiB of 15 GiB.

### Disk-read waits

Effective load rate (mount size from `docs/G0_INPUTS.md` over load seconds, rerun): Phi-4 29.3 GB / 110 s = 0.27 GB/s; Qwen3-14B about 29.5 GB / 99 s = 0.30 GB/s; Mistral 94.3 GB / 372 s = 0.25 GB/s. That is a floor on the read rate, because load also includes quantization and GPU copies. It is consistent across three models of very different size, which points to input reads as the main cost. In the full 4,000-row run (`fork_full4000_timeline.jsonl`) the timeline's read counter totals about 304 GiB over 20,150 s; the GLM stage averages 50 MiB/s and r27 16 MiB/s by that counter, the other stages under 3 MiB/s. Since mmap reads are not counted, these are lower bounds and do not isolate a disk-wait share of the GLM stage.

The `read_mib` counter in the preview-run timeline (`fork_preview_timeline.jsonl`, 3 visible rows, 748 s) totals only about 7.9 GB, against about 304 GiB in the full run above, so it does not reflect the input reads: the model mounts are not counted by `psutil` block-device counters, and memory-mapped safetensors reads do not appear in `/proc/self/io`. Use the load rate above, not `read_mib_per_s`, to judge input reads. First-read timing of the full input set remains uninstrumented (the mount check only stats files, 3.5 to 4.4 s for 40 mounts).

## Limits

- The CPU rehearsal exercised the template, not the real models; `char_nb` is a placeholder.
- GPU time for this PR: one preview run of the instrumented fork (about 0.2 h) and one 4,000-row stand-in run (about 5.6 h of notebook time on 2xT4, started 2026-12-25 01:44 UTC).
- The Kaggle quota counters do not show whether CPU kernels count; the template kernel is CPU-only.
