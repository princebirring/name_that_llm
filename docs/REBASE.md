# Re-base on the current public lineage (task B2)

Status: **phase 1 only. Nothing has been pushed to Kaggle and nothing submitted.**

## Chosen notebook

`kaggle_rebase/ntl_rebase_equal_class_balance.ipynb`, pulled unchanged from
https://www.kaggle.com/code/harshitakumari256/ntl-equal-class-balance-0-783
(pulled 2026-12-29 with `kaggle kernels pull -m`; the page is at version 2).
Kernel for our account: `pbirring/ntl-rebase-equal-class-balance` (private, GPU, internet off).
Only `kernel-metadata.json` differs from the source metadata (id, title, code file, private); the 45 attached inputs are the source's, pending mirrors.

### Score evidence

The Kaggle CLI and API expose no per-version score and no version history, and the notebook pages are rendered client-side, so scores could not be read programmatically. What is known:

| Claim | Evidence | Status |
|---|---|---|
| Equal Class Balance, version 1, public 0.783 | Its own notebook text (table: same notebook without the change 0.780 twice, with the change 0.783) and the ATLAS Pair Decisions notebook, which links `scriptVersionId=389446806` and says "The linked version earned 0.783" | Stated by two independent authors; not read from the score page |
| ATLAS Pair Decisions V9 (latest), 0.785 | None in the notebook. Its text says its two Dec 28 versions scored 0.780 and that the notebook "receives its own score from Kaggle" | **Unverified.** Needs the version list on the notebook page |
| Source-author lineage readings | areebbb V32 0.780, V34 0.781, V35 0.779 (quoted in the ATLAS text) | Context only |

The pulled Equal Class Balance notebook is version 2; version 1 is the one that read 0.783. The difference between the two versions is not visible through the API. The notebook header still says 0.783 and its logic matches the 0.783 description (sinkhorn 0.75, target mix 1.0, equal reader weights, float16 Mistral, 8 h 30 limit), so it is the best-evidenced choice. Open check for a human with a browser: on both pages, open the version list and note each version's displayed public score and date.

Alternative pulled for comparison, not packaged: dennis6886 ATLAS Pair Decisions V9 (58 cells, expanded source, adds Kimi review at 90/10 mix on the same 0.75/1.0 correction). If its page shows a verified 0.785, swap it in the same way (`kaggle kernels pull dennis6886/name-that-llm-atlas-pair-decisions -m`). It needs the inputs below and nothing else (its `kernel-metadata.json` lists the same 45 sources).

## Inputs (45 sources, all attached by reference for now)

Same as the 0.769 fork (see `kaggle_fork/docs/G0_INPUTS.md` and its README for owner, size and licence of each) with these changes:

| Source | Change vs fork | Size | Licence |
|---|---|---|---|
| dataset `chesteryuan/mistral-small-24b-base-2501-nf4` | added (prequantised Mistral) | 12.2 GB | Apache 2.0 |
| dataset `harshitakumari256/ntl-flash-pair-archive` | added (Flash ranker weights, hash-checked) | 0.36 MB | CC BY-SA 4.0 (share-alike) |
| dataset `emilianoneosephiroth/ntl-qwen3-14b-pair-adapters` | added (pair reader adapters; the pair reader is **not run**) | 1.4 GB | Unknown |
| model `naotaka1128/ntl-gemma4-31b-text-nf4/Transformers/default/1` | added (Gemma-4 31B NF4) | 18 GB | Apache 2.0 |
| model `mistral-ai/mistral-small-24b` | removed (replaced by the chesteryuan copy) | | |

Licence flags carried over from the fork: share-alike (`nishantdahal/ntl-handwriting-blend`, `harshitakumari256/ntl-atlas-bundle`, and the new flash pair archive); no licence stated (`nuridudak/ntl-q14-lora-v4`, `lightningv08/ntl-olmo2-native24-final-inference-assets`, the three `jinghengwu` segment sets, `takasuh168/qwen38-27b-nf4-name-that-llm`, and the new pair adapters); unverified model terms (Kimi K3, GLM-5.3).
Kernel source `estopadilla/ntl-glm-prefix-ab` is also attached.

Mirror status: no mirrors exist yet. Mirrors will be named `pbirring/ntl-mirror-<slug>` and the slug table will be added here when each is verified. Until then `kernel-metadata.json` keeps the original sources. The licence list is not finished; the pair-adapter dataset is flagged and will not be mirrored or approved until the survey says otherwise.

## Checks done (no run)

- Notebook is valid JSON, nbformat 4.4, 59 cells; all `%writefile` worker bodies and plain code cells parse with `ast.parse` (0 errors).
- 3-row preview path: against the real competition `test.csv` the preview detector returns True. The header of `stage_worker.py` (preview detection, CPU TF-IDF fallback, validation, checkpoint `00_cpu`) was run locally on that file and wrote a valid 3-row submission in 17 s. The model stages cannot run locally (no CUDA, no mounted inputs); on Kaggle the preview run executes the `FAST_COMMIT` branches and asserts the final stage is `00_cpu`.

## Stage guards and budget

- The main process runs `stage_worker.py` under `guard()`; the clock starts at notebook start (`time.monotonic()`), the limit is 8 h 30 (`LIMIT=8*3600+30*60`).
- At the limit the worker process group is killed (SIGKILL) and the newest checkpoint that passes `validate_submission` is restored and scored. Checkpoints in order: `00_cpu` (TF-IDF fallback), `01_base` (readers and sinkhorn), `02_glm`, `03_prefix`, `04_kimi`, `05_gpt`, `06_atlas`, `07_flash`, `08_sibling`. Tags sort lexically, so the newest complete stage wins. Recovery after the kill takes seconds, leaving about 30 minutes to the 9 h cap.
- The pair reader (2700 s stage timeout) is left out. Readers carry their own `bicl_max_min` timeouts inside `infer.py`.
- A killed stage mid-write cannot corrupt the output: checkpoints are written to `pending` and renamed, and each candidate is re-validated.
- Not verified: per-stage timings of this notebook. The fork (0.769) hidden rerun ended at most 7 h 18 min including queue; this notebook adds a Gemma-4 31B reader, up to 6 replies per prompt and the Kimi paired review, so slack is smaller. The runtime log will come from the runtime survey (not started); expect the final stages to be the ones dropped if the limit hits.

## Licence flags to resolve before finals

Full per-input audit (sizes, licences, mirrors): https://github.com/princebirring/name_that_llm/pull/20 (`docs/rebase_inputs.md`, open at time of writing). Flags recorded here so they are not lost:

- `emilianoneosephiroth/ntl-qwen3-14b-pair-adapters`: licence Unknown.
- `harshitakumari256/ntl-flash-pair-archive`: CC BY-SA 4.0 (share-alike).
- Other inputs: licence unclear or share-alike (see the list under "Inputs" and the audit above).
- Phi-4 and Llama (`jagatkiran/microsoft-phi-4`, `alexchilton/llama-3-1-8b-base`): model licence conditions need checking.

All of these are to be resolved before finals.

## GPU quota

`get_accelerator_quota_statistics` on 2026-12-29: GPU 62,295 s used (17.30 h) of 108,000 s (30 h), TPU 0 of 72,000 s, refresh 2027-01-02 00:00 UTC. Whether hidden-test reruns bill this quota is not shown by any earlier record in this repo (the Dec 24 fork rerun fell in the previous window). To settle it: read the GPU figure immediately before and after the next submission finishes; interactive/scheduled kernel runs do bill it, so the delta of a submission-only run is clean evidence.

## Commands (not run)

```
# push (starts a full run: do not run without go-ahead)
~/tools/kaggle-venv/bin/kaggle kernels push -p kaggle_rebase
# status / output
~/tools/kaggle-venv/bin/kaggle kernels status pbirring/ntl-rebase-equal-class-balance
~/tools/kaggle-venv/bin/kaggle kernels output pbirring/ntl-rebase-equal-class-balance -p /tmp/rebase_out --file-pattern 'variant-proof.json|submission.parquet'
# submit the notebook output (after a complete run, with the go-ahead)
~/tools/kaggle-venv/bin/kaggle competitions submit name-that-llm -k pbirring/ntl-rebase-equal-class-balance -f submission.parquet -v <version> -m 'rebase on equal class balance lineage'
```
