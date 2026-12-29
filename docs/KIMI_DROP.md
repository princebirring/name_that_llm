# Kimi drop test (PRI-27)

Question: does removing the Kimi-K3 stage from the final blend (3,603 s of the 20,161 s profile, 17.9%) cost accuracy beyond noise? Keep the stage only if it does.

## What the Kimi stage is

In the G0 fork it is not a blend member. `kimi_plan.update` is a late vote on the close calls Kimi read: for each read row the original top two classes (plus `kimi-k3` when it is third and a GLM contrast exists) are re-scored as `scores + 0.08 * probe + shift`, and the argmax wins. Dropping Kimi means keeping the argmax of the pre-Kimi scores. Replaying "full" therefore means rerunning that vote on every replay sample; `kimi_drop_test.kimi_vote` is a port, and `tests/test_kimi_drop.py::test_vote_matches_fork_update` checks it against the fork's own `update` (exec'd from the notebook) on 400 random rows including the typography filter.

## Result: the exact delta is not measured; bounds below

**The exact delta cannot be reported yet.** The replay needs, per train row, the pre-Kimi blend scores and the Kimi vote (`probe`, `shift`, which rows were read). Neither exists:

- The OOF store (`oof_store.py`, PR #10) is code only; the repo and this machine hold no populated store (the only parquet is the TF-IDF baseline OOF).
- The fork never runs Kimi on train rows. Its probe (`kprobe_d9_69_c01.npz`) and contrast weights (`kint3_fusion_d9i_top3_kp69.json`) were released by third parties and fitted on `train.csv` (fold structure not documented; assume all of it), so votes computed on train rows would be optimistic for the full blend and bias the test toward keeping Kimi. The loader refuses such votes unless `allow_leaky=True`.

What is needed (both need a GPU session, not run here):
1. The pre-Kimi blend as an OOF store member (prompt-grouped folds, log-softmaxed `decision_scores` output).
2. Kimi layer-69 probe and contrast shift for train rows from a probe refit inside the folds (or on rows the authors did not train on, e.g. the PRI-12 pool), saved as `kimi_votes.parquet` + `kimi_votes.meta.json` with `"leak_free": true` (columns in `kimi_drop_test.py`). Kimi is compute-bound (PR #12 profile), so reading train rows costs GPU time; limit it to the close calls the stage would read.

## Tooling (ready, tested on synthetic stores)

```
python scripts/kimi_drop_test.py --store <store> --base <pre-kimi member> --votes <store>/kimi_votes.parquet --out docs/kimi_drop_result.json
```

100 replay seeds, 10 fold sets, default/k1/k3 regimes, paired on identical samples, prompt-bootstrap 95% CI (1,000 draws) on the default regime. dBA = BA(drop) - BA(full).

Rule (`drop_verdict`): drop only if default mean dBA >= -0.001, CI lower bound > -0.002, and k1 and k3 means >= -0.002 (the harness's `accept` tolerance). If it passes, the stage's 3,603 s (about 1 h) is freed with no loss beyond noise. In the notebook that is `DROP_KIMI = True` in `kaggle_refit_submit/`.

Synthetic checks (`tests/test_kimi_drop.py`): zero-delta votes give dBA exactly 0 and a drop verdict; informative votes make dBA clearly negative and block the drop; harmful votes favour the drop; leaky or incomplete vote files are refused.

## Not replayed

The fork's cap (the stage is discarded when it changes more than 25% of its reads or 8% of all rows) needs the full test size; a cap hit already means "no Kimi".

## Bounds from the public stack OOF (v2)

Inputs checked on 2026-12-29: the OOF store holds no populated members; the PRI-16 branch has no store; `tbn12321/ntl-stack-oof` v2 holds the final stack output only (`lp`, no members, no Kimi votes); no fork run saved Kimi votes on train rows. So the real vote is still unmeasurable.

What can be bounded: the vote reads about 260 of 4,000 rows (PRI-11 profile, 6.5%), and `kimi_plan.update` discards the whole vote if it changes more than 25% of the rows it read. So Kimi can change at most about 1.6% of rows. `kimi_drop_test.run_bounds` replays that ceiling on the public stack OOF (2,699 rows, prompt-grouped folds, 100 replay seeds, 10 fold sets, paired, prompt-bootstrap CI): reads are the smallest top-2 gaps, and every allowed flip is made in Kimi's favour (best) or against it (worst). Run `scripts/kimi_drop_bounds.py`; numbers in `docs/kimi_drop_bounds.json`.

| Regime | BA with drop | BA, vote best case | BA, vote worst case | dBA(drop - vote): best / worst |
|---|---|---|---|---|
| default | 0.7978 | 0.8130 | 0.7842 | -0.0153 (CI -0.019, -0.012) / +0.0135 (CI +0.011, +0.017) |
| k3 | 0.7961 | 0.8059 | 0.7853 | -0.0098 / +0.0108 |
| k1 | n/a | | | samples hold about 11 rows, so the 25% cap rounds to zero flips; not informative |

Reading: dropping Kimi cannot cost more than about 1.5 points of balanced accuracy in the default regime, and cannot gain more than about 1.4 points. The expected value is far inside that range: it equals the number of flips times (2p - 1), p being the share of flips that are right, and p is unknown. The accept rule above (default dBA >= -0.001) therefore cannot be shown from this bound. Caveats: the stack OOF is not the fork's blend and is optimistic (OOF 0.797 against 0.758 public), so the real runner-up-is-correct share is higher than here; the cap is what limits the numbers.

Decision for v2: `DROP_KIMI = True` by default (it frees 3,603 s and reduces the chance of a runtime failure); its effect on accuracy remains unmeasured, bounded at about +-1.5 points. Switch it on in cell 1 if the first leaderboard check suggests Kimi was worth its hour.
