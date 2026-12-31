# Candidate B: "0.796 | Six Replies, Four Readers" (areebbb), patched to use a public copy of the adapter

Notebook pulled with `kaggle kernels pull areebbb/0-796-six-replies-four-readers -m` on 2026-12-30 (version 47 of 47;
page shows Best Score 0.796 V47, V43 = 0.785; Apache 2.0).

## Why it is patched

The writer stage reads a LoRA adapter from the dataset `chelseathng/ntl-clm14-c1`. The author deleted that dataset on
2026-12-30 (its page returns 404 and the original notebook's input list shows "[Dataset no longer available]"). Run as
pulled, the preview stops after about 85 seconds with `FileNotFoundError: chelseathng/ntl-clm14-c1/adapter_c1.json`
(two attempts, with the original slug and with a copy attached under its new name but the old lookup).

Two public copies appeared the same day. We attach `azzamradman/ntl-clm14-c1-copy` (files `adapter_c1.safetensors`,
`adapter_c1.json`, 257 MB, CC BY-SA 4.0, "unchanged copy"). We cannot compare it with the original, so the weights are
unverified.

## Differences from the pulled version

Notebook: one cell changed, the cell that writes `ntl_stage_54.py`. The function `wr_dir` still looks in the two original
places, then falls back to `/kaggle/input/*/<file>`, `/kaggle/input/datasets/*/*/<file>` and `/kaggle/input/*/*/<file>`,
prints `wr_dir: using <path>`, and if nothing is found lists the `clm14` folders it can see. The copy mounts at
`/kaggle/input/ntl-clm14-c1-copy`.

`kernel-metadata.json`:

| Field | Pulled | Here | Why |
|---|---|---|---|
| `id` | `areebbb/0-796-six-replies-four-readers` | `<your-kaggle-username>/ntl-796-six-replies-four-readers` | replace the placeholder with the username you run it under |
| `title` | `0.796 | Six Replies, Four Readers` | `ntl-796-six-replies-four-readers` | must match the id slug |
| `is_private` | false | true | |
| `id_no` | author's id | removed | belongs to the original; can make a push fail |
| `dataset_sources` | first entry was empty `""` (the deleted dataset) | `azzamradman/ntl-clm14-c1-copy` | the writer adapter; without it the stage raises |

## What it is

V43 (dennis6886's ATLAS Pair Decisions code, about 0.785) plus a last-stage "writer model" (Qwen3-14B base NF4
`chesteryuan/qwen3-14b-base-nf4-prequant` + class-tagged LoRA, CC BY-SA 4.0). It reads the least certain replies first and
stops four minutes before the notebook limit, which is **8 h 45 min** (the 0.783 notebook uses 8 h 30). A full run therefore
lasts close to 8 h 41 min, about 15 minutes below the 9 h cap.

## Run

From a machine with the Kaggle CLI signed in as the account in `id`:

```
python -m kaggle kernels push -p kaggle_796
python -m kaggle kernels status <your-kaggle-username>/ntl-796-six-replies-four-readers
```

The push runs the 3-row preview (3 min 31 s on 2026-12-30). Its log must contain `wr_dir: using .../adapter_c1.json` and
`Writer model check: N of M replies read`; if the writer is skipped or the stage raises, the adapter dataset is not
attached or not found. The full hidden-test run starts when the notebook version is submitted to the competition.

## Status

- Preview with the public copy: passed 2026-12-30 (`Writer model check: 28 of 36 replies read, right among six 0.893`,
  both writer shards exit 0, `submission.parquet` written, `00_cpu` recovery report clean, total 211 s).
- Submitted: ____ ; public score: ____ ; total runtime: ____ .
