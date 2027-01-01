# Candidate: kaggle_796 plus the peer rerank (FJNUSLW)

`kaggle_796/` (areebbb V47, 0.796) with one added decision step after the Writer, ported from
[fjnulinweisong / "0.797 | FJNUSLW | Peer Rerank, No Extra LLM Passes"](https://www.kaggle.com/code/fjnulinweisong/0-797-fjnuslw-peer-rerank-no-extra-llm-passes)
(pulled 2027-01-01 with `kaggle kernels pull`; the notebook calls itself V1 and reports 0.797 public on V1; it is derived from V47).
The Kaggle CLI does not expose the page licence. The notebook text keeps the upstream Apache 2.0 credits and CC BY-SA 4.0 for the adapter.

Adapter copy: same as `kaggle_796`, `azzamradman/ntl-clm14-c1-copy`. Its two files were downloaded and hashed on 2027-01-01 and match the
SHA-256 values the peer notebook asserts for the original (`adapter_c1.json` dde89c6c...8326b, `adapter_c1.safetensors` 2e937307...940e3),
so the copy is now verified. The peer attaches a different mirror (`kaijunlin404/ntl-clm14-c1-by-chelseathng-mirror`); we do not.

## What changed against `kaggle_796`

| Where | Change |
|---|---|
| new top markdown cell | variant note |
| new cells `rival66.py`, `group66.py` | verbatim from the peer (numpy only) |
| `ntl_stage_54.py` | `wr_verify` (SHA-256 of the adapter), `PARAM66`; after the unchanged Writer decision is saved and checkpointed as `09_writer`, a second step recomputes the decision from the same Writer rows with switch penalty 0.65 (was 1.00) and the peer adjustment, and checkpoints `10_peer`; preview adds a CPU check of the module's worked example |
| `stage_worker.py` | drops the trailing `09_writer` checkpoint (the stage writes it, then `10_peer`) |
| `variant-proof.json` | `variant` gets a `-care66` suffix |

Not taken from the peer (they are not the rerank): the weight read-ahead (`model_ahead.py`, `AHEAD` in `infer.py`, staged load in
`bicl_reader.py`), the CPU safety snapshots (`_tail58`), the short-write loop in `bicl_reader.py`, the guard change `LIMIT` 8 h 45 to 8 h 48
and the Writer stop 8 h 41 to 8 h 44, `wr_warm` budget, the duplicate-row assertion in `wr_read`, and the adapter mirror.
The guard (8 h 45) and Writer stop (8 h 41) stay as in `kaggle_796`.

Rows the peer step may change: only those with a complete read (exactly six candidates and the current answer among them, text 8 to 288
tokens). Other rows keep the upstream answer, including rows where `kaggle_796`'s Writer would have changed them; this is the peer's rule.
Guards: more than 30% changed vs upstream, or more than 18% changed vs the Writer-only answer, skips the step and keeps the Writer answer.

## Inputs and model passes

Same `dataset_sources`, `kernel_sources`, `model_sources` and `competition_sources` as `kaggle_796`. No new input, no extra model pass.

## Runtime

The added work is numpy on the 18 scores per reply: 0.04 s for 20,000 rows and 0.12 s for 60,000 (M-series CPU, synthetic), plus one 257 MB
SHA-256 (about 1 s), one extra parquet write and one extra checkpoint. Estimate under a minute, against about 3 min of slack between the Writer stop plus
its 45 s kill window and the 8 h 45 min guard. A full run stays near 8 h 41 min to 8 h 42 min, about 15 min under the 9 h cap.
If the step raises, `Peer step skipped, Writer answer kept` is printed and the Writer answer (09_writer) is used.

## Gate (docs/REPLAY_CV.md), CPU, proxy_stack, `--folds store --seeds 30`

`gate_peer_rerank.py` runs the peer adjustment on the base's 18 log-probs with the sample's prompt ids as groups.
The Writer term, the 0.65 switch penalty and the complete-read rule need Writer log-likelihoods, which the store does not have, so they are not measured.

- Gate result: dBA +0.0000 in every regime, FAIL (`docs/gate_results/peer_rerank_gate_all.json`, `..._uncertain.json`). This is not evidence against the change:
  a replay sample holds about 60 replies, below the module's own evidence threshold (reliability 0), so the step correctly does nothing.
- Diagnostic on all 2,699 train rows with true prompt groups (`diag_full_oof.py`, `docs/gate_results/peer_rerank_full_oof_diag.json`): reliability 0.98,
  207 changes, 164 fixed, 22 broken, BA 0.7969 to 0.8495 (+0.0526, prompt bootstrap 95% CI +0.0415 to +0.0637). This is an upper bound with oracle groups on a
  base that has no group-exclusivity step; the 0.796 pipeline already applies Sinkhorn, sibling assignment and ATLAS, so it does not transfer.
  The peer reports +0.002 to +0.003 on top of the full pipeline, measured on a different proxy (stupidxie's E11B OOF).

## Run

```
python -m kaggle kernels push -p kaggle_796_rerank
```

Slug `pbirring/ntl-796-rerank-peer` (private). The preview log must contain `Adapter bytes verified`, `Writer model check: ...` and `Peer step check passed care66`.

## Status

- Not pushed, not run. Public score: ____ ; runtime: ____ .
