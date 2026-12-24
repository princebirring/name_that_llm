# Pool build report (PRI-12)

Aggregate numbers only; no train text. Regenerate with `python -m pool.build --data-dir <dir> --out <dir> --seed 42`.

## Headline

- Rows in: 487,320 (Open Pool 482,593 + Claude-24k new rows 4,727; 19,426 Claude rows already in the pool were skipped).
- Rows surviving steps 2-3: 466,738. **Total removal fraction: 4.22%** (below the 15% flag level).
- `pool_full.parquet`: 459,103 rows
- `pool_clean.parquet`: 419,554 rows
- `holdout_panel.parquet`: 7,119 rows
- Holdout panel: 400 prompt clusters, sha256 `1642fd6cca2300007eda71fe282e0de7ad05dcf0e0b43b1c02e0da5fdb4c238d`.
- Runtime 6.8 min (load 0.4, similarity 5.3, select + write 0.8). Peak RAM: main process 5.83 GB, worker processes 1.57 GB resident in total at the end of the similarity pass (jobs=6); sum 7.40 GB.

## Input columns

Open Pool v23 (`ntl_open_pool.parquet`): `id`, `text`, `model`, `lab`, `prompt_group`, `source_dataset`, `source_file`, `source_license`, `origin_hint`, `n_words`, `also_in`, `n_sources`, `max_cos_train`, `max_sim_train_prompt`, `style_score`, `flag_kb_proxy`, `flag_gemini37_routing_risk`, `flag_near_train_prompt`, `flag_train_prompt_regen`, `prompt_canon`, `panel_labels`, `prompt_evidence`, `gen_reasoning`, `gen_reasoning_evidence`, `gen_reasoning_raw`, `gen_route`, `gen_served_model`, `gen_date`, `flag_kb_proxy_after_ruling`, `match_weight`, `w_both`, `src_w`, `panel_w`, `w`.

Claude-24k (`claude_generations.parquet`): `id`, `model`, `text`, `prompt_id`, `prompt_type`, `prompt`, `n_target`, `user_message`, `words`, `api_settings`, `api_model`, `stop_reason`, `input_tokens`, `output_tokens`, `stage`, `generated`.

Used: weight = pool `w` (Claude additions 1.0; kimi-k3 multiplied by reasoning setting: high x1.0, default/off x0.5, all others incl. unknown x0.25; nothing dropped for reasoning alone unless `--kimi-keep` is given); prompt = `prompt_canon` + `prompts.parquet:prompt_text` (Claude: `prompt`). Claude replays are marked by `prompt_type == train_prompt_replay`.

## Exclusions by reason

First-match-wins in the order shown. `standalone` = rows the rule would remove on its own.

| reason | removed (marginal) | standalone | % of rows in |
|---|---|---|---|
| unknown_label | 0 | 0 | 0.000 |
| flag_near_train_prompt | 2,309 | 2,309 | 0.474 |
| train_regen | 0 | 0 | 0.000 |
| claude24k_train_replay | 4,304 | 5,069 | 0.883 |
| exact_train_text | 0 | 0 | 0.000 |
| train_prefix150 | 0 | 1 | 0.000 |
| near_dup_train | 0 | 0 | 0.000 |
| train_prompt_sim | 1,336 | 4,923 | 0.274 |
| train_passage_sim | 110 | 708 | 0.023 |
| exact_dup_pool | 0 | 0 | 0.000 |
| kimi_reasoning | 0 | 0 | 0.000 |
| gemini_emdash | 3,601 | 3,614 | 0.739 |
| gemini_parens | 1,186 | 1,261 | 0.243 |
| gemini37_reroute | 0 | 0 | 0.000 |
| line_break | 63 | 94 | 0.013 |
| markdown | 50 | 67 | 0.010 |
| refusal | 1 | 1 | 0.000 |
| length | 7,622 | 7,879 | 1.564 |

### Threshold sweep (rows with max cosine >= t, before precedence)

| rule | rows |
|---|---|
| passage_cos>=0.2 | 5,344 |
| passage_cos>=0.25 | 1,895 |
| passage_cos>=0.3 | 708 |
| passage_cos>=0.4 | 78 |
| passage_cos>=0.5 | 4 |
| passage_cos>=0.8 | 0 |
| prompt_cos>=0.2 | 11,422 |
| prompt_cos>=0.25 | 6,643 |
| prompt_cos>=0.3 | 4,923 |
| prompt_cos>=0.4 | 3,232 |
| prompt_cos>=0.5 | 2,558 |

Active thresholds: near-duplicate 0.8, prompt 0.3, passage 0.3 (CLI flags). Rows with prompt text: 298,720. Similarity = mean of word 1-2 and char 3-5 TF-IDF cosines (idf from the reference set).

### By label

| label | rows in | claude24k_train_replay | flag_near_train_prompt | gemini_emdash | gemini_parens | length | line_break | markdown | refusal | train_passage_sim | train_prompt_sim |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-5.5 | 23,994 | 0 | 0 | 0 | 0 | 408 | 0 | 1 | 0 | 1 | 29 |
| gpt-5.6-luna | 39,028 | 0 | 0 | 0 | 0 | 652 | 5 | 7 | 0 | 9 | 43 |
| gpt-5.6-sol | 33,115 | 0 | 0 | 0 | 0 | 553 | 0 | 0 | 0 | 9 | 44 |
| gpt-5.6-terra | 36,218 | 0 | 0 | 0 | 0 | 699 | 7 | 3 | 0 | 14 | 40 |
| gpt-6-astra | 31,277 | 0 | 0 | 0 | 0 | 287 | 4 | 5 | 0 | 10 | 45 |
| gemini-3.1-pro-preview | 19,294 | 0 | 10 | 687 | 251 | 269 | 3 | 1 | 1 | 0 | 22 |
| gemini-3.6-flash | 26,046 | 0 | 0 | 1,491 | 257 | 254 | 7 | 0 | 0 | 0 | 23 |
| gemini-3.7-flash | 11,584 | 0 | 0 | 1,062 | 232 | 72 | 0 | 0 | 0 | 2 | 12 |
| gemini-3.8-flash | 31,881 | 0 | 16 | 361 | 446 | 431 | 29 | 0 | 0 | 2 | 27 |
| claude-fable-5 | 32,283 | 941 | 459 | 0 | 0 | 388 | 0 | 1 | 0 | 20 | 188 |
| claude-opus-4-6 | 31,920 | 938 | 522 | 0 | 0 | 729 | 0 | 19 | 0 | 14 | 202 |
| claude-opus-4-8 | 33,713 | 948 | 492 | 0 | 0 | 394 | 0 | 3 | 0 | 15 | 212 |
| claude-opus-5 | 27,853 | 449 | 217 | 0 | 0 | 412 | 0 | 7 | 0 | 4 | 153 |
| claude-sonnet-5 | 35,838 | 1,028 | 548 | 0 | 0 | 642 | 1 | 3 | 0 | 10 | 207 |
| qwen3.8-max | 5,816 | 0 | 0 | 0 | 0 | 37 | 0 | 0 | 0 | 0 | 20 |
| glm-5.3 | 18,841 | 0 | 10 | 0 | 0 | 636 | 0 | 0 | 0 | 0 | 20 |
| glm-5.3-flash | 27,678 | 0 | 28 | 0 | 0 | 524 | 7 | 0 | 0 | 0 | 25 |
| kimi-k3 | 20,941 | 0 | 7 | 0 | 0 | 235 | 0 | 0 | 0 | 0 | 24 |

### By source (rows in / dropped / kept)

| source | in | dropped | full | clean | panel |
|---|---|---|---|---|---|
| adisak/name-that-llm-generated-passages-18-models | 103,033 | 3,504 | 99,529 | 99,529 | 0 |
| ystsuji/ntl-stage1-pool-union-meta | 50,103 | 1,049 | 48,760 | 48,760 | 294 |
| kaanefekeles/ntl-claude-api-generations | 25,365 | 7,102 | 18,230 | 18,230 | 33 |
| drjcfmd/ntl-generated-v2 | 20,400 | 469 | 17,778 | 17,778 | 2,023 |
| harshitkmr/ntl-google-gen-v1 | 17,798 | 221 | 17,568 | 17,568 | 9 |
| trnhip/ntl-api-gen | 16,818 | 281 | 16,384 | 16,384 | 153 |
| prvsiyan/name-that-llm-claude-paragraphs | 14,514 | 647 | 13,863 | 13,863 | 4 |
| abdullah1afify/ntl-generations | 14,314 | 338 | 13,656 | 9,850 | 242 |
| kilupy/ntl-claude-family-passages | 14,148 | 1 | 14,147 | 0 | 0 |
| elliotthankinson/ntl-exact-gens-v3 | 13,359 | 364 | 12,724 | 12,724 | 271 |
| markbarney/ntl-matched-passages-five-models-1k | 12,954 | 400 | 12,554 | 12,554 | 0 |
| arxitekton/ntl-claude-gen-v1 | 12,463 | 211 | 11,396 | 11,396 | 856 |
| willrice/name-that-llm-openrouter-harvest | 12,083 | 188 | 11,356 | 11,356 | 480 |
| darragh1walsh/ntl-kaggle-ai-gen-run-1 | 7,589 | 241 | 7,321 | 2,374 | 27 |
| kirderf/ntl-stage1-proxy | 7,562 | 590 | 6,972 | 6,972 | 0 |
| kiffaz210/ntl-glm53-nebius-gens | 7,323 | 223 | 7,058 | 7,058 | 42 |
| c0nn1e/ntl-gemini-37-38-flash-matched-pairs | 6,836 | 189 | 6,416 | 6,416 | 231 |
| tadeuhayashida/ntl-gen003-claude-panel | 5,927 | 12 | 5,869 | 5,869 | 46 |
| kirderf/ntl-proxy-gens | 5,461 | 1,049 | 4,412 | 4,412 | 0 |
| adurey/ntl-proxy-gen-20261031 | 4,742 | 91 | 4,651 | 0 | 0 |
| prvsiyan/prvsiyans-extended-name-that-llm-dataset | 4,583 | 443 | 4,139 | 4,139 | 1 |
| elliotthankinson/ntl-tells-v4 | 4,393 | 296 | 4,097 | 3,653 | 0 |
| vbandaru/ntl-extra-passages-w05 | 4,359 | 104 | 4,026 | 4,026 | 229 |
| lxdlxdlxd/ntl-synth-generations-v1 | 4,348 | 144 | 3,923 | 3,923 | 258 |
| aswathvanan/ntl-proxy-passages | 4,254 | 81 | 4,081 | 4,081 | 92 |
| davidpiln/ntl-vertex-gemini-gen | 4,187 | 213 | 3,958 | 3,958 | 16 |
| abhinavsaipodugu/ntl-proxy-gpt-gemini-passages | 3,914 | 65 | 3,697 | 3,697 | 152 |
| alessandrolair/ntl-kaggle-benchmarks-generated-passages | 3,701 | 90 | 3,576 | 3,576 | 35 |
| lucasboesen/ntl-free-proxy-generations | 3,674 | 143 | 3,383 | 3,383 | 148 |
| alperen5252525/ntl-vertex-gemini-proxy-gpt-generations | 3,573 | 103 | 3,281 | 3,281 | 189 |
| kilupy/ntl-18-model-corpus | 3,359 | 38 | 3,321 | 0 | 0 |
| arxitekton/ntl-claude-gen-v2 | 3,313 | 34 | 3,052 | 3,052 | 227 |
| coiland1/ntl-newauth-cg | 3,294 | 58 | 3,236 | 3,236 | 0 |
| parkjinsu1/ntl-kb-proxy-panels | 2,908 | 86 | 2,773 | 0 | 0 |
| pardheev/ntl-proxy-extra-passages | 2,819 | 38 | 2,716 | 2,716 | 65 |
| michaelsemenoff/ntl-pool-v3 | 2,800 | 76 | 2,697 | 2,697 | 22 |
| dedruck/ntl-proxy-gen | 2,560 | 42 | 2,317 | 2,317 | 201 |
| nischaydnk/ntl-topic-synthetic-18llms | 2,538 | 82 | 2,456 | 2,456 | 0 |
| michaelsemenoff/ntl-own-extra-v1 | 2,532 | 52 | 2,358 | 2,358 | 110 |
| seyitkaangunes/ntl-extra-api-passages | 2,314 | 42 | 2,174 | 2,174 | 98 |
| kenandemirci/ntl-glm-gemini-generations | 2,279 | 47 | 2,127 | 2,127 | 105 |
| adisak/kimi-k3-reasoning-passages | 2,248 | 17 | 2,231 | 2,231 | 0 |
| yutoab/ntl-free-proxy-thin-labels | 2,119 | 78 | 2,041 | 2,041 | 0 |
| mathleteutd/ntl-12-model-proxy-passages | 2,063 | 57 | 2,006 | 2,006 | 0 |
| vidhikishorwaghela/ntl-own-proxy-generations | 2,018 | 46 | 1,972 | 1,972 | 0 |
| zeminglii/ntl-own-exact-route-generations | 2,000 | 56 | 1,841 | 1,315 | 45 |
| zbigniewkirchner/ntl-extra-gpt-passages | 1,949 | 35 | 1,841 | 1,841 | 73 |
| dhananjayk2609/ntl-panel-gap-passages-kaggle-benchmarks | 1,942 | 77 | 1,805 | 0 | 0 |
| philipvallen/ntl-pools | 1,628 | 53 | 1,542 | 1,542 | 33 |
| tadeuhayashida/ntl-claude-fable-5-generations | 1,609 | 23 | 1,565 | 1,565 | 21 |
| danielandresmiranda/ntl-openrouter-glm-kimi | 1,482 | 66 | 1,405 | 1,405 | 8 |
| bingli283/ntl-gen-pilot-v1 | 1,477 | 15 | 1,456 | 1,456 | 6 |
| trnhip/ntl-proxy-gen | 1,456 | 30 | 1,424 | 1,424 | 2 |
| chosunghwan/ntl-gemini-new-prompts | 1,440 | 64 | 1,376 | 1,376 | 0 |
| ghazarosbarseghyan91/ntl-host-gpt56-siblings | 1,182 | 31 | 1,151 | 1,151 | 0 |
| tongyuexiao/ntl-gemini-flash-37-38-collection | 1,048 | 4 | 1,044 | 1,044 | 0 |
| ankiteshtiwari/ntl-blocks-v1 | 1,027 | 17 | 1,010 | 0 | 0 |
| zitaoxu2002/ntl-proxy-passages-pre-ruling | 1,026 | 28 | 997 | 997 | 1 |
| carlosoponce/ntl-own-proxy-passages | 973 | 42 | 930 | 930 | 1 |
| ziyuzhou1207/ntl-zz-proxy-generations | 972 | 22 | 950 | 950 | 0 |
| dophuchung/ntl-proxy-generations | 963 | 11 | 918 | 918 | 34 |
| haileycheng/name-that-llm-same-prompt-passages | 899 | 17 | 862 | 862 | 20 |
| kaplinskiy/ntl-gpt-proxy-passages | 887 | 4 | 830 | 830 | 53 |
| illiadolenko/ntl-generated-corpus-v1 | 882 | 13 | 817 | 817 | 52 |
| jadkutbi/ntl-own-proxy-generations | 874 | 18 | 811 | 811 | 45 |
| simonrba/ntl-pool-extra | 737 | 20 | 683 | 683 | 34 |
| asiralabi/ntl-src | 715 | 5 | 710 | 710 | 0 |
| nuridudak/ntl-130k-clean-passages | 714 | 15 | 699 | 699 | 0 |
| prvsiyan/ntl-own-prompt-generations-v1 | 703 | 16 | 687 | 687 | 0 |
| earthmaker/ntl-own-prompt-generations | 698 | 17 | 681 | 681 | 0 |
| alperen5252525/ntl-public-passage-pool-v1 | 594 | 14 | 562 | 562 | 18 |
| aitahmednasser/ntl-kaggle-ai-gen | 593 | 14 | 579 | 0 | 0 |
| rainycloudss/ntl-free-proxy-fresh-prompts | 513 | 8 | 493 | 493 | 12 |
| keshavatearth/ntl-gpt-new-prompts-v1 | 496 | 6 | 490 | 490 | 0 |
| aniruduh9/ntl-hard-supplement | 495 | 16 | 440 | 0 | 0 |
| coltondowning/ntl-passages-non-claude-classes | 447 | 34 | 413 | 413 | 0 |
| hansamaqht/name-that-llm-glm-extra | 434 | 0 | 434 | 434 | 0 |
| beroli/ntl-benchmark-c2-generated-panels | 432 | 18 | 414 | 0 | 0 |
| beroli/ntl-benchmark-c1-generated-panels | 328 | 10 | 318 | 0 | 0 |
| coltondowning/ntl-panel-completion | 233 | 81 | 152 | 152 | 0 |
| nimithashreea/ntl-proxy-candidate-generations-20261110 | 218 | 1 | 217 | 0 | 0 |
| aridiosilva2/ntl-claude-api-passages-v2 | 112 | 21 | 91 | 91 | 0 |
| toanplam/ntl-fresh-generation-pilot-nov08 | 103 | 2 | 101 | 0 | 0 |
| tamerlanomralinov/ntl-matched-bench-gen-r1 | 50 | 0 | 50 | 0 | 0 |
| mrralphie/ntl-pool-b2m | 30 | 2 | 26 | 26 | 2 |
| dominicjamil/ntl-pools | 10 | 10 | 0 | 0 | 0 |
| swaroopmeher/ntl-public-data-sub1020 | 7 | 1 | 6 | 6 | 0 |

## Per-label counts

| label | pool_full.parquet | pool_clean.parquet | holdout_panel.parquet |
|---|---|---|---|
| gpt-5.5 | 23,079 | 20,594 | 451 |
| gpt-5.6-luna | 37,690 | 34,952 | 592 |
| gpt-5.6-sol | 31,945 | 29,571 | 541 |
| gpt-5.6-terra | 34,869 | 32,507 | 571 |
| gpt-6-astra | 30,409 | 28,420 | 504 |
| gemini-3.1-pro-preview | 17,770 | 16,658 | 261 |
| gemini-3.6-flash | 23,599 | 21,691 | 346 |
| gemini-3.7-flash | 10,004 | 10,004 | 200 |
| gemini-3.8-flash | 29,996 | 27,609 | 514 |
| claude-fable-5 | 29,851 | 26,664 | 435 |
| claude-opus-4-6 | 29,162 | 24,821 | 326 |
| claude-opus-4-8 | 31,303 | 26,635 | 340 |
| claude-opus-5 | 26,301 | 22,807 | 297 |
| claude-sonnet-5 | 33,035 | 27,701 | 360 |
| qwen3.8-max | 5,436 | 5,141 | 323 |
| glm-5.3 | 17,776 | 17,493 | 399 |
| glm-5.3-flash | 26,656 | 26,359 | 438 |
| kimi-k3 | 20,222 | 19,927 | 221 |

### kimi-k3 by reasoning setting

Kimi rows kept: full 20,222, clean 19,927, panel 221. Weights multiply the pool's `w`; the panel takes only `high` and `default` kimi rows. Typography columns are the share of rows with the feature (mean words for the last), over all input rows of that setting, compared with train kimi-k3.

| gen_reasoning | rows_in | kept_full | kept_clean | panel | weight_x | emdash | curly | parens | semicolon | mean_words |
|---|---|---|---|---|---|---|---|---|---|---|
| low | 6,993 | 6,926 | 6,926 | 0 | 0.250 | 0.789 | 0.226 | 0.035 | 0.378 | 115.9 |
| default | 5,904 | 5,754 | 5,754 | 36 | 0.500 | 0.663 | 0.401 | 0.077 | 0.375 | 106.0 |
| high | 3,663 | 3,450 | 3,450 | 185 | 1.000 | 0.494 | 0.442 | 0.044 | 0.574 | 116.0 |
| unknown | 2,305 | 2,115 | 1,820 | 0 | 0.250 | 0.737 | 0.071 | 0.062 | 0.432 | 109.6 |
| off | 1,702 | 1,615 | 1,615 | 0 | 0.500 | 0.416 | 0.434 | 0.054 | 0.263 | 110.7 |
| other | 374 | 362 | 362 | 0 | 0.250 | 0.321 | 0.369 | 0.061 | 0.217 | 104.5 |

Train kimi-k3 (150 rows): em dash 0.520, curly quotes 0.373, parentheses 0.007, semicolons 0.613, mean words 107.4.

## Typography vs train

Share of rows containing the feature (mean words for the last table).

### em dash —

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 0.133 | 0.167 | 0.173 | 0.146 |
| gpt-5.6-luna | 0.367 | 0.316 | 0.316 | 0.432 |
| gpt-5.6-sol | 0.273 | 0.224 | 0.227 | 0.251 |
| gpt-5.6-terra | 0.227 | 0.265 | 0.270 | 0.285 |
| gpt-6-astra | 0.087 | 0.182 | 0.180 | 0.194 |
| gemini-3.1-pro-preview | 0.000 | 0.000 | 0.000 | 0.000 |
| gemini-3.6-flash | 0.000 | 0.000 | 0.000 | 0.000 |
| gemini-3.7-flash | 0.007 | 0.000 | 0.000 | 0.000 |
| gemini-3.8-flash | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-fable-5 | 0.832 | 0.778 | 0.806 | 0.857 |
| claude-opus-4-6 | 0.753 | 0.701 | 0.735 | 0.853 |
| claude-opus-4-8 | 0.627 | 0.617 | 0.652 | 0.797 |
| claude-opus-5 | 0.813 | 0.768 | 0.793 | 0.879 |
| claude-sonnet-5 | 0.733 | 0.763 | 0.795 | 0.903 |
| qwen3.8-max | 0.033 | 0.054 | 0.052 | 0.050 |
| glm-5.3 | 0.820 | 0.753 | 0.760 | 0.842 |
| glm-5.3-flash | 0.793 | 0.766 | 0.771 | 0.886 |
| kimi-k3 | 0.520 | 0.657 | 0.661 | 0.502 |

### curly quotes

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 0.467 | 0.611 | 0.612 | 0.450 |
| gpt-5.6-luna | 0.547 | 0.606 | 0.606 | 0.537 |
| gpt-5.6-sol | 0.580 | 0.585 | 0.586 | 0.445 |
| gpt-5.6-terra | 0.480 | 0.585 | 0.585 | 0.454 |
| gpt-6-astra | 0.487 | 0.631 | 0.630 | 0.552 |
| gemini-3.1-pro-preview | 0.060 | 0.315 | 0.317 | 0.203 |
| gemini-3.6-flash | 0.193 | 0.351 | 0.358 | 0.257 |
| gemini-3.7-flash | 0.307 | 0.400 | 0.400 | 0.300 |
| gemini-3.8-flash | 0.260 | 0.384 | 0.387 | 0.311 |
| claude-fable-5 | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-opus-4-6 | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-opus-4-8 | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-opus-5 | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-sonnet-5 | 0.000 | 0.005 | 0.004 | 0.003 |
| qwen3.8-max | 0.293 | 0.498 | 0.512 | 0.294 |
| glm-5.3 | 0.000 | 0.000 | 0.000 | 0.000 |
| glm-5.3-flash | 0.000 | 0.000 | 0.000 | 0.000 |
| kimi-k3 | 0.373 | 0.317 | 0.322 | 0.398 |

### parentheses

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 0.000 | 0.021 | 0.021 | 0.002 |
| gpt-5.6-luna | 0.047 | 0.056 | 0.057 | 0.012 |
| gpt-5.6-sol | 0.013 | 0.028 | 0.029 | 0.002 |
| gpt-5.6-terra | 0.020 | 0.034 | 0.035 | 0.005 |
| gpt-6-astra | 0.013 | 0.028 | 0.028 | 0.002 |
| gemini-3.1-pro-preview | 0.000 | 0.000 | 0.000 | 0.000 |
| gemini-3.6-flash | 0.007 | 0.000 | 0.000 | 0.000 |
| gemini-3.7-flash | 0.007 | 0.000 | 0.000 | 0.000 |
| gemini-3.8-flash | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-fable-5 | 0.027 | 0.062 | 0.052 | 0.007 |
| claude-opus-4-6 | 0.000 | 0.049 | 0.041 | 0.003 |
| claude-opus-4-8 | 0.013 | 0.042 | 0.034 | 0.000 |
| claude-opus-5 | 0.020 | 0.038 | 0.035 | 0.003 |
| claude-sonnet-5 | 0.007 | 0.069 | 0.055 | 0.019 |
| qwen3.8-max | 0.000 | 0.010 | 0.010 | 0.000 |
| glm-5.3 | 0.013 | 0.068 | 0.066 | 0.018 |
| glm-5.3-flash | 0.000 | 0.051 | 0.050 | 0.009 |
| kimi-k3 | 0.007 | 0.054 | 0.052 | 0.005 |

### semicolons

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 0.607 | 0.400 | 0.400 | 0.552 |
| gpt-5.6-luna | 0.427 | 0.361 | 0.358 | 0.476 |
| gpt-5.6-sol | 0.620 | 0.412 | 0.412 | 0.575 |
| gpt-5.6-terra | 0.520 | 0.415 | 0.413 | 0.585 |
| gpt-6-astra | 0.527 | 0.414 | 0.415 | 0.552 |
| gemini-3.1-pro-preview | 0.193 | 0.155 | 0.157 | 0.238 |
| gemini-3.6-flash | 0.227 | 0.177 | 0.176 | 0.347 |
| gemini-3.7-flash | 0.233 | 0.207 | 0.207 | 0.380 |
| gemini-3.8-flash | 0.280 | 0.208 | 0.205 | 0.426 |
| claude-fable-5 | 0.336 | 0.264 | 0.277 | 0.432 |
| claude-opus-4-6 | 0.153 | 0.121 | 0.128 | 0.190 |
| claude-opus-4-8 | 0.240 | 0.206 | 0.219 | 0.344 |
| claude-opus-5 | 0.540 | 0.405 | 0.411 | 0.485 |
| claude-sonnet-5 | 0.233 | 0.202 | 0.213 | 0.314 |
| qwen3.8-max | 0.393 | 0.347 | 0.362 | 0.545 |
| glm-5.3 | 0.340 | 0.300 | 0.303 | 0.424 |
| glm-5.3-flash | 0.480 | 0.290 | 0.292 | 0.482 |
| kimi-k3 | 0.613 | 0.401 | 0.404 | 0.710 |

### mean words

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 110.3 | 113.1 | 112.1 | 111.1 |
| gpt-5.6-luna | 115.4 | 113.4 | 112.8 | 114.0 |
| gpt-5.6-sol | 118.9 | 114.5 | 114.0 | 115.2 |
| gpt-5.6-terra | 113.3 | 112.8 | 112.1 | 114.2 |
| gpt-6-astra | 117.8 | 114.8 | 114.0 | 115.3 |
| gemini-3.1-pro-preview | 119.3 | 106.6 | 106.8 | 99.8 |
| gemini-3.6-flash | 111.2 | 103.6 | 103.7 | 106.0 |
| gemini-3.7-flash | 117.1 | 102.5 | 102.5 | 124.3 |
| gemini-3.8-flash | 100.7 | 105.2 | 105.3 | 106.4 |
| claude-fable-5 | 112.5 | 111.1 | 112.2 | 109.4 |
| claude-opus-4-6 | 115.1 | 114.0 | 114.0 | 112.5 |
| claude-opus-4-8 | 123.6 | 112.8 | 113.4 | 115.2 |
| claude-opus-5 | 123.4 | 114.2 | 114.4 | 112.8 |
| claude-sonnet-5 | 120.0 | 117.8 | 117.4 | 118.0 |
| qwen3.8-max | 108.3 | 110.6 | 111.3 | 117.0 |
| glm-5.3 | 110.3 | 112.9 | 113.1 | 112.4 |
| glm-5.3-flash | 119.2 | 114.3 | 114.4 | 116.0 |
| kimi-k3 | 107.4 | 111.5 | 111.7 | 114.9 |

## Per-fold check (5-fold StratifiedGroupKFold on train `prompt_id`, seed 42)

Max and 99.9th-percentile of each pool row's max cosine to the fold's held-out train passages. Must be < 0.3.

**pool_full**

| fold | n_heldout_train | rows | max | p99_9 |
|---|---|---|---|---|
| 0 | 539 | 459,103 | 0.28379 | 0.17261 |
| 1 | 540 | 459,103 | 0.29678 | 0.20106 |
| 2 | 540 | 459,103 | 0.29853 | 0.19811 |
| 3 | 540 | 459,103 | 0.29973 | 0.20035 |
| 4 | 540 | 459,103 | 0.29989 | 0.18531 |

**holdout_panel**

| fold | n_heldout_train | rows | max | p99_9 |
|---|---|---|---|---|
| 0 | 539 | 7,119 | 0.23438 | 0.20561 |
| 1 | 540 | 7,119 | 0.19764 | 0.18027 |
| 2 | 540 | 7,119 | 0.28895 | 0.18904 |
| 3 | 540 | 7,119 | 0.20850 | 0.19274 |
| 4 | 540 | 7,119 | 0.26881 | 0.22638 |

All fold maxima < 0.3: **True**.

## Notes

- `text` is stored as in the source; matching uses NFKC + casefold + alnum-only normalisation.
- Licences: see `licences.csv`. `clean` = CC0 / CC BY / CC BY-SA / MIT / Apache-2.0 and not `flag_kb_proxy_after_ruling`; unknown or README-only licences are excluded from clean.
