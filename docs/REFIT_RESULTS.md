# PRI-13 refit head: feature runs and verdict

Three GPU sessions (kernels `pbirring/ntl-refit-features`, `-s2`, `-s3`) read the paired GLM-5.3 INT4 + Flash IQ3 stage on pool and panel rows and saved the 115-column matrix the fork's head would be fed. The offline step (`scripts/refit_evaluate.py`) refits the PB115 head and compares it with the shipped head on the replay CV. This scores the head alone, not the full fork blend.

## Coverage

| Session | Kernel | Rows read | Notebook time |
| -- | -- | -- | -- |
| 1 | `ntl-refit-features` v2 | 4,439 pool | 16,089 s (4.47 h) |
| 2 | `ntl-refit-features-s2` v1 | 4,406 pool | 18,452 s (5.13 h) |
| 3 | `ntl-refit-features-s3` v1 | 2,733 (1,169 pool, 1,564 panel) | 11,823 s (3.28 h) in the log; the quota page billed about 4.84 h |

Session 3 read 2,733 rows: 1,169 pool rows (all that were left) and 1,564 panel rows. Queues 1 to 3 were cut by the notebook's four-queue limit, so **448 of the 2,012 panel rows were not read**. Total: all **10,014 pool rows** (5,184 prompt clusters, 555 to 560 rows per label) and **1,564 panel rows** (74 to 99 per label). Every dump is finite and all ids are unique across the 12 queue files. A first failed attempt (about 32 s, np.load fix in PR #13) is included in the quota figure. Each stage exits 1 after the dump is written, on the expected `entropy_ref out of reach` step (placeholder base logits).

## Replay compare (100 seeds, pool rows)

| Regime | Shipped head BA | Refit head BA | Mean diff | Seeds won | Share of seeds with a positive diff (p_pos) |
| -- | -- | -- | -- | -- | -- |
| default | 0.1217 | 0.2473 | +0.1256 (95% CI 0.118 to 0.135) | 100/100 | 1.00 |
| k1 | 0.1212 | 0.2453 | +0.1241 | not counted | 1.00 |
| k3 | 0.1215 | 0.2482 | +0.1267 | not counted | 1.00 |

The kill rule counts seeds only on the default regime. k1 and k3 have no confidence interval: the bootstrap is run on the default regime only (`n_boot=0` for the others), so their `ci95` is `null` in `docs/refit_final_result.json` (it was stored as `NaN`, which strict JSON parsers reject).

100/100 wins measures resampling stability: the 100 seeds resample the same 10,014 pool rows. It is not a held-out check. Folds group rows by `prompt_id`, which for pool rows is the prompt cluster (5,184 clusters; `refit/assemble.py`), so near-duplicate prompts of one cluster do not straddle folds; near-duplicates across different clusters were not tested.

All accept checks pass. Earlier partial results (4,439 and 8,845 rows) gave +0.113 and +0.128, so the gain is stable as rows are added.

## Panel (1,564 rows, never used to fit)

Shipped head BA 0.1336, refit head BA 0.2509, difference +0.117 (95% CI 0.095 to 0.137). The CI is a bootstrap over prompt clusters. Of the 2,012 panel rows selected, 448 were not read; the queues were ordered as selected, with the cutoff set by the four-queue limit and not by row properties, but the properties of the unread rows (length, class) were not checked. The panel comes from the same builder and clustering as the pool, so it is a pool-to-pool check.

## Kill rule

A draw is one replay seed on the default regime; kill if fewer than 60 of 100 are won by the refit head. Result: **100/100 wins, so the refit is not killed.** The panel agrees with the replay, but both are pool-distribution data (see the later diagnosis below).

Standalone head BA is on a different scale from the full blend (0.12 to 0.25 here, against 0.769 for the full blend), because the extraction sessions ran with placeholder base logits and exited on `entropy_ref out of reach`. The +0.12 standalone lift is therefore a relative signal only; the real gate was the full-blend run in `pbirring/ntl-refit-submit`.

Limits: head alone, not the full fork blend; 448 panel rows unread; the pool rows were also used in the replay CV. The refit head dataset (all 10,014 pool rows, panel excluded) is the private Kaggle dataset `pbirring/ntl-refit-head` (version 2).

Raw result: `docs/refit_final_result.json`.

Reproduce (CPU only; the input paths are those of the downloaded kernel outputs and datasets, which were not recorded):

```
python scripts/refit_evaluate.py --features <dir with queue_*.npz> --rows <rows_meta.csv> \
    --pb115-dir <ntl-prefixb-full-115 dir> --train-csv <competition train.csv> \
    --out docs/refit_final_result.json --seeds 100
```

## Later diagnosis: the refit work is stopped

The results above are kept as recorded in the three sessions. A later read-only diagnosis (PRI-13) found that they did not transfer to the public test:

- The replay CV and the panel both score the head on pool-distribution rows, and the public test follows the train distribution. The shipped head scores BA 0.2393 on held-out train rows against 0.1217 on pool rows and 0.1336 on panel rows.
- On held-out train rows (5 folds grouped by prompt_id, 150 prompts), the refit head (train plus 10,014 pool rows) against the shipped head (train only) gains +0.005 (95% CI -0.009 to +0.019) in 18-class BA. That is not distinguishable from zero. So the replay and panel gains (+0.1256 and +0.117) are mostly in-distribution fitting of the pool.
- The head touches at most about 30% of rows (`--max-cover 0.30`) and a run is rejected if more than 25% of predictions change, so a head-level gain is diluted in the blend.
- Public score: refit v2 scored 0.761 against 0.762 for the shipped head, within the public SE of about 0.01.
- No row-level leakage was found in the replay CV.

The refit work is stopped. The 0.762 submission stays. The kill-rule verdict above ("not killed") is the result on pool-distribution rows only and is not evidence of a public gain. Source: the PRI-13 read-only diagnosis report (CPU analysis only; no kernel runs or submissions).
