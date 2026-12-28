# Kimi drop test (PRI-27)

Question: does removing the Kimi-K3 stage from the final blend (3,603 s of the 20,161 s profile, 17.9%) cost accuracy beyond noise? Keep the stage only if it does.

## What the Kimi stage is

In the G0 fork it is not a blend member. `kimi_plan.update` is a late vote on the close calls Kimi read: for each read row the original top two classes (plus `kimi-k3` when it is third and a GLM contrast exists) are re-scored as `scores + 0.08 * probe + shift`, and the argmax wins. Dropping Kimi means keeping the argmax of the pre-Kimi scores. Replaying "full" therefore means rerunning that vote on every replay sample; `kimi_drop_test.kimi_vote` is a port, and `tests/test_kimi_drop.py::test_vote_matches_fork_update` checks it against the fork's own `update` (exec'd from the notebook) on 400 random rows including the typography filter.

## Result: not measured, no data

**No delta can be reported yet.** The replay needs, per train row, the pre-Kimi blend scores and the Kimi vote (`probe`, `shift`, which rows were read). Neither exists:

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
