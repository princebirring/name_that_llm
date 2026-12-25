# Leak-free OOF store (PRI-10)

Code: `oof_store.py`. Tests: `tests/test_oof_store.py`. Builds on `replay_cv.py` (PRI-9).

Per member `<store>/<member>.parquet` and `<member>.meta.json`.

- Parquet: `id, prompt_id, fold, y`, then 18 columns `lp_<label>` (natural log-probs, label order = sorted labels, rows must sum to 1 after exp).
- Meta: config and `config_hash`, `labels`, `leak_free`, `n_rows`, `fold_file_hash`, `model_seeds`, `replay_seeds`, `grouped_ba` (full-group OOF), `replay_ba` for default/k1/k3 (pooled mean and SD over seeds), `per_class_recall`, `confusion` (rows true, columns predicted), `notes`.

Guards:
- `write_member` rejects missing columns, duplicate ids, unknown labels, non-finite or unnormalised log-probs, and folds that are not prompt-disjoint.
- Members with `leak_free=False` (e.g. public adapters trained on all of train) are stored and flagged, but kept out of `leaderboard` and `load_members` unless `include_leaky=True`.
- `load_members` aligns members by id and refuses mixed label order or different fold assignments (via `fold_file_hash`).
- `leaderboard` ranks members by default-regime replay BA, with grouped BA and k1/k3 beside it. `error_overlap` gives pairwise both-wrong share and Jaccard of error sets.

Scope: the frozen holdout panel moved to PRI-12 (BEAT_THE_LEADERS_PLAN section 2.4); this ticket keeps only the OOF store.
