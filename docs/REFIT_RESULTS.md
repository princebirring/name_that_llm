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

| Regime | Shipped head BA | Refit head BA | Mean diff | Seeds won |
| -- | -- | -- | -- | -- |
| default | 0.1217 | 0.2473 | +0.1256 (95% CI 0.118 to 0.135) | 100/100 |
| k1 | 0.1212 | 0.2453 | +0.1241 | 1.00 |
| k3 | 0.1215 | 0.2482 | +0.1267 | 1.00 |

All accept checks pass. Earlier partial results (4,439 and 8,845 rows) gave +0.113 and +0.128, so the gain is stable as rows are added.

## Panel (1,564 rows, never used to fit)

Shipped head BA 0.1336, refit head BA 0.2509, difference +0.117 (95% CI 0.095 to 0.137).

## Kill rule

A draw is one replay seed on the default regime; kill if fewer than 60 of 100 are won by the refit head. Result: **100/100 wins, so the refit is not killed.** The panel agrees with the replay.

Limits: head alone, not the full fork blend; 448 panel rows unread; the pool rows were also used in the replay CV. The refit head dataset (all 10,014 pool rows, panel excluded) is the private Kaggle dataset `pbirring/ntl-refit-head` (version 2).

Raw result: `docs/refit_final_result.json`.
