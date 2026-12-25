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

To add a real member: `Spec(Member("glm", ["models/x/glm/pytorch/p1/1", "glm"], {"config.json": None}), predict, weight, load)`, where `predict(ctx)` returns an `(n_test, 18)` array in `ctx.labels` order. Rehearse the 9 h budget with `REHEARSE_ROWS = 4000` in the last cell; that run writes only under `/kaggle/working/rehearsal/`.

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

## 9 h budget at about 4,000 hidden rows

| Stage group | Est. s at 4,000 rows | Basis |
|---|---|---|
| bicl_phi4 | 1,106 to 1,122 | load + 156 tokens/text x 4,000 / smoke tok/s |
| bicl_q14 | 1,120 to 1,138 | same |
| bicl_mistral | 2,103 to 2,342 | same |
| **Measured subtotal (3 readers)** | **4,330 to 4,600 (1.2 to 1.3 h)** | extrapolated, not measured at scale |
| Native Qwen reader (40% of blend), r27 (Qwen3.8 27B NF4), DeBERTa, TF-IDF/SVC prefit unpack | not measured | needs a full run |
| GLM-5.3 and Flash streamed readers, Kimi-K3 layer-by-layer reader | not measured | needs a full run |
| Class-LM member, ATLAS, cross review, sibling and typography passes | not measured | needs a full run |
| **Only hard bound** | **hidden-test rerun finished within 7 h 18 min including queue time** | PR #8 reproduction note (submission 60405465) |

So the fork fits 9 h with at most about 1.7 h of margin, and the three measured readers are only about 1.2 to 1.3 h of that. The other 6 h or so is the GLM, Kimi, r27, native and review stages, which are unmeasured here: their wall times need an instrumented full run (about 9 h of quota, to be approved separately). The smoke throughput includes warm-up on one small batch, so the reader estimates are rough and could be off by tens of percent either way.

### Memory findings (preview run)

- VRAM: Phi-4 and Qwen3-14B peak at 14.2 and 13.9 GiB on a T4 whose capacity is 15 GiB (about 94%). Anything added next to them (a bigger batch, a second model) risks an out-of-memory failure. Mistral NF4 is at 9.0/7.6 GiB.
- RAM: process-tree peak is 25.8 to 26.0 GiB while the readers load. Kaggle GPU sessions have about 29 GB of RAM (not checked in this run), so this is close to the limit; do not hold extra copies of weights in host memory.

### Disk-read waits

Effective load rate (mount size from `docs/G0_INPUTS.md` over load seconds, rerun): Phi-4 29.3 GB / 110 s = 0.27 GB/s; Qwen3-14B about 29.5 GB / 99 s = 0.30 GB/s; Mistral 94.3 GB / 372 s = 0.25 GB/s. That is a floor on the read rate, because load also includes quantization and GPU copies. It is consistent across three models of very different size, which points to input reads as the main cost. If the full run reads about 1 TB of GLM, Kimi and IQ3 segments once at that rate, that is on the order of an hour of waiting (an extrapolation, not a measurement).

The `read_mib` counters in the timeline (about 7.9 GB in total) do not reflect this: the model mounts are not counted by `psutil` block-device counters, and memory-mapped safetensors reads do not appear in `/proc/self/io`. Use the load rate above, not `read_mib_per_s`, to judge input reads. First-read timing of the full input set remains uninstrumented (the mount check only stats files, 3.5 to 4.4 s for 40 mounts).

## Limits

- The CPU rehearsal exercised the template, not the real models; `char_nb` is a placeholder.
- No full 9 h run and no GPU session over about 15 minutes was used. GPU time for this PR: one preview run of the instrumented fork, about 0.2 h.
- The Kaggle quota counters do not show whether CPU kernels count; the template kernel is CPU-only.
