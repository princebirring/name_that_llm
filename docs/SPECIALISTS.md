# Sibling specialists (PRI-16)

Code: `specialist.py`, `scripts/step0_group_confusion.py`, `scripts/eval_triangle_rerank.py`. Tests: `tests/test_specialist.py`.

- **Role:** top-2 re-rank only. Acts when both stack top-2 labels are in the group and p1 - p2 < tau; inside the group the stack's within-group distribution is blended with the specialist's (weight w), group mass unchanged. tau in {0.1,0.2,0.3,0.5}, w in {0.25,0.5,0.75,1.0}, fitted on the fit folds inside the replay candidate.
- **Training data:** PRI-12 pool only (`pool_clean`), at most 3,000 rows per class plus balanced weights (`build_triangle_dataset`). No train.csv rows, so every train row is out-of-fold with one model.
- **Base:** `proxy_stack` (tbn12321/ntl-stack-oof v2, CC0) loaded into the OOF store.
- **Acceptance:** A1/A3 via `replay_cv.accept`, A2 (dBA >= +0.003 and within-group BA >= +2 pts), A4 (other-class recall drop <= 1 pt) in `evaluate_rerank`.

## Step 0 (2026-12-28): BA points lost to within-group confusion, proxy_stack

proxy_stack grouped BA 0.7969, replay default 0.8019 (harness folds).

| Group | Within-group loss (BA pts) | All errors of these labels (BA pts) |
|---|---|---|
| GLM triangle | 1.23 | 3.12 |
| Claude 5-way | 3.93 | 5.53 |
| GPT 5-way + kimi-k3 | 5.44 | 6.56 |
| Gemini Flash 3.6/3.7/3.8 | 4.96 | 5.52 |

Triangle confusion (true row, predicted column; glm-5.3, glm-5.3-flash, claude-fable-5): 126/1/9, 1/135/7, 8/7/104. GLM vs Flash is nearly clean (2 errors); the loss is fable vs the two GLMs.
