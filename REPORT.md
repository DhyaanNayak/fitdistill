# FitDistill: write-up

Status 2026-12-13. All numbers come from `results/eval_summary.json`, `results/eval_table.md`, `results/teacher_vs_gold.json` (the teacher row) and `results/preds/*.meta.json`. They were computed after the `is_posting` fix (see Bugs). R is the hand-written `title_fits` rule (fit only).

## Question and key findings

The classifier covers two target roles, AI Engineer and GTM Engineer, plus visa eligibility. The question: how much of Claude's quality does a model that runs on an 8 GB laptop GPU keep, at what latency and cost, and is an LLM needed at all?

Short answer:

- A fine-tuned 149M encoder, ModernBERT-base, matches a LoRA-tuned Qwen3-1.7B on role fit. On one latency harness (HF transformers, batch 1) it is about 18x faster at p50 (27.3 ms against 488.2 ms) and within noise of Claude on eligibility.
- A TF-IDF + logistic-regression baseline is strong on fit and weak on eligibility.
- Claude's low GTM-fit score was mostly a prompt problem. With my rubric in the system prompt, Haiku goes from GTM-fit F1 0.329 to 0.785 and eligibility from 0.590 to 0.769. That run, not the no-rubric one, is the fair Claude reference for GTM. Its GTM CI [0.667, 0.880] overlaps every local model, so no ordering is claimed. Sonnet with the rubric was not run (budget).
- **The teacher is the anchor, and no student beats it.** The silver labels the students learned from (Haiku with my rubric, in the labelling run) score AI-fit F1 0.947 [0.910, 0.975], GTM-fit F1 0.950 [0.891, 0.989] and eligibility macro-F1 0.995 [0.985, 1.000] against gold, on the 1,174 gold rows that have a silver label. On fit every trained local model overlaps the teacher; on eligibility TF-IDF, ModernBERT, LoRA seed 0 and the 4B model are below it (non-overlapping CIs) and the other two LoRA runs overlap it. So "matches the teacher on fit, mostly below it on eligibility" is the supported reading, not "beats Claude". Details and limits under Results, The teacher against gold.
- **Seed noise is as large as most of the differences between local models.** Two rank-32 LoRA runs with identical settings differ in seed only, and their eligibility macro-F1 is 0.815 and 0.925. Single-run gaps between LoRA, ModernBERT, rank 64 and the 4B model are not claimed anywhere below.
- The LoRA models flag postings that rule out sponsorship more often than ModernBERT does: `not_eligible` recall is 0.951 to 0.988 in all three 1.7B LoRA runs against 0.878 (CIs separate only for rank 64). Haiku with the rubric recalls 0.988 of them, but over-predicts the class.
- Qwen3-4B QLoRA, trained for 0.444 of an epoch in 4-bit, does not beat the 1.7B models (fit F1 within noise, eligibility 0.688 with a very wide CI) and is about 3x slower. It is not a like-for-like size comparison.
- **No trustworthy GTM operating point exists yet.** With thresholds chosen on valid, AI recall on gold falls below 0.95 for TF-IDF, ModernBERT and the LoRA model, and the GTM thresholds collapse to near zero (valid has 17 GTM positives with silver labels).
- The untrained Qwen failures are a capability gap under this prompt, not a parsing problem: lenient parsing does not rescue them (see Results).
- The hand-written rule R scores AI-fit F1 0.827 [0.754, 0.886] and GTM-fit F1 0.686 [0.542, 0.800]. On GTM fit, ModernBERT and TF-IDF beat it (non-overlapping CIs); on AI fit, TF-IDF does. R's recall is biased upward (see Caveats), so its true performance is probably lower.
- Open: a real serving stack, a human-labelled subset, more seeds, a full-epoch 4B run, Sonnet with the rubric.

## Task and data

**Task.** There are two parts, which share one label format (`train/format.py`, `fmt-v1`).

- **Part 1, role fit.** Given a target role and a job title, output `fit` (yes or no) and a `reason` from a closed set of six.
- **Part 2, eligibility.** Given a posting (location, plus description capped at 6,000 characters), output one of `uk_sponsorship`, `remote_global`, `intl_sponsor_or_relocation`, `not_eligible` or `unknown`. Eligibility is judged for an applicant who needs visa sponsorship, so a single-country remote role counts as on-site.
- **Apply decision.** `apply` = `fit` is yes AND eligibility is not `not_eligible`.

**Training data.** Silver labels come from Claude Haiku, run through my Claude Code subscription (no API key, so the only cost is the subscription).

- **Sources:** HF `fantastic-jobs/7-million-jobs`, Kaggle `arshkon/linkedin-job-postings`, the Reed API, CRM titles, and synthetic hard cases.
- **Split:** 80/10/10 by rows, stratified, and grouped to avoid leakage. Titles are grouped by normalised title and postings by normalised company. The groups of all gold items go to test.
- **Build:** `build-v4`, seed `fitdistill-13`.

| File | Rows |
|---|---|
| train (after easy-negative downsampling) | 16,407 (28,404 before) |
| valid | 3,372 |
| test_silver (secondary, not used in this report) | 5,212 |
| gold | 1,200 |

**Easy-negative downsampling** applies to train only. Silver rows labelled `no`, with reason `off_role` and confidence >= 0.9, were kept at a rate of 0.25: 4,018 kept, 11,997 dropped. One side effect: the train prior shifts toward positives and hard negatives, so raw probabilities are not calibrated to the original base rate.

**Gold.** 1,200 rows: 764 title rows and 436 posting rows, across the two targets.

- **Fit** is scored on all 1,200 rows. Positives: AI Engineer 151, GTM Engineer 42.
- **Eligibility** is scored on the 200 rows with a non-null gold eligibility label. Support in those 200 rows:

  | Class | Rows |
  |---|---|
  | unknown | 85 |
  | not_eligible | 82 |
  | remote_global | 23 |
  | uk_sponsorship | 5 |
  | intl_sponsor_or_relocation | 5 |

**The gold labels were made by `claude-fable-5-2`, not a human.** On 2026-12-01 I decided to treat them as human gold (`data/build/BUILD.json`: `gold_labels_treated_as`). So every score below measures agreement with that labeller.

The silver labels (Haiku) and the gold labels (a Claude model) come from the same model family, so agreement may look better than it would against true human labels. The planned Sonnet audit and the human-agreement ceiling were not run.

## Systems

Every system was evaluated on the same 1,200 gold rows. CIs are 95% percentile bootstrap CIs that resample leakage groups (`eval/metrics.py: group_bootstrap_cis`).

| System | What it is | Training / settings |
|---|---|---|
| R | Hand-written `title_fits` rules (fit only, no eligibility) | `rules/title_fit.py` (`title_fits`, frozen from my job-search tool), scored by `baselines/rules_r.py`. Input: title and target role only. The eligibility regexes were never vendored. Binary, so no `p_yes`, calibration or operating point. It never answers `seniority_mismatch` |
| TF-IDF + LR | sklearn, CPU | C=10, balanced class weights, tuned on valid; 206 s to train and tune |
| ModernBERT-base | 149M encoder, 3 heads (fit, reason, eligibility), mean pooling | 6 epochs, lr 5e-5, max_len 2048; 3,169 s to train, 2.8 GB training VRAM |
| Qwen3-1.7B LoRA | bf16 LoRA, rank 32, lr 2e-4, 1 epoch, loss on completions only | 1,026 steps, 7.25M tokens, 5,597 s, 4.71 GB peak VRAM |
| Qwen3-0.6B / 1.7B zero-shot and 5-shot | Untrained; greedy decoding, `enable_thinking=False`, max 96 new tokens | Batch 4 |
| `*-lenient` Qwen (four systems) | Same four untrained systems rerun with raw text stored and a lenient parser (code fences, wrapper objects) | Batch 4; `parse` block in each `.meta.json` |
| Claude Haiku 5.5, Sonnet 5.5 | Zero-shot via the API; structured outputs (JSON schema), thinking off. The rubric is not in the prompt | max_tokens 512, concurrency 4 |
| `claude-haiku-rubric` | Haiku 5.5 with my rubric appended to the system prompt (rubric sha256 in the `.meta.json`; text not published) | max_tokens 512, concurrency 4, thinking disabled, `max_usd` 0.75 |
| Qwen3-1.7B LoRA rank 64 | Same recipe as rank 32 with rank 64, alpha 128, seed 0 | 1,026 steps (1 epoch), 7,080 s, 5.10 GB peak VRAM |
| Qwen3-1.7B LoRA rank 32, second seed (`-s2`) | Identical to the first rank-32 run except `seed` 1 (the first run used 0) | 1,026 steps, 7,469 s, 4.71 GB peak VRAM |
| Qwen3-4B QLoRA rank 32 | nf4 4-bit base (bf16 compute), rank 32, alpha 64, lr 2e-4, seed 0, loss on completions only | **456 of 1,026 steps = 0.444 epoch**, stopped by the 160-minute time budget (the step cap was 750); 9,387 s, 3.27M of 7.25M tokens, 4.21 GB peak VRAM. Weights pinned by `PINNED_REVISIONS` in `eval/common.py` |

**LoRA sweep.**

- **Grid:** ranks 8, 16 and 32 crossed with learning rates 1e-4 and 2e-4, at 0.25 epoch each.
- **Selection:** the mean of AI-fit F1, GTM-fit F1 and eligibility macro-F1 on a 600-row subset of valid.
- **Results:** the winner was rank 32, lr 2e-4 (0.725). Next came rank 32, lr 1e-4 (0.673), then rank 16, lr 2e-4 (0.628).
- **The winner is at the edge of the grid on both axes** (largest rank, largest lr). Rank 64 was tested later at the full epoch (below); a higher learning rate is still untested.
- Selection scores are noisy at 0.25 epoch because the valid subset has few GTM positives. The gaps between the top three (0.725, 0.673, 0.628) come from a single seed, and the seed noise measured later (below) is of that order. Treat them as a coarse guide only.

**Claude cost.**

- $4.28 in total against a $5 cap, at the list prices in the run's price table.
  - Rubric run (Haiku with the rubric in the prompt): $0.114. 566,430 input, 39,191 output, 23,248 cache-write and 3,444,600 cache-read tokens (`claude-haiku-rubric.meta.json`).
  - Reported no-rubric run (2026-12-03, correct schema per row kind): Haiku $0.114, Sonnet $2.258.
  - Superseded first run (title prompts forced into the posting schema): Haiku $0.088, Sonnet $1.703.
  - The clean run cost more because the shorter title-schema requests fell below the prompt-cache minimum (cache-read tokens dropped from 701K to 253K).
- For Sonnet, "thinking off" means sending `{"type": "between_tools"}`. `baselines/claude_api.py` documents that as the no-thinking setting for that model.

## Results

Systems are grouped as baselines, trained local models, Claude, untrained Qwen, then the lenient reruns. Cells show the point estimate and its [95% CI].

| System | AI-fit F1 | GTM-fit F1 | Eligibility macro-F1 | not_eligible recall | Invalid rate | p50 ms |
|---|---|---|---|---|---|---|
| R (rules) | 0.827 [0.754, 0.886] | 0.686 [0.542, 0.800] | n/a | n/a | 0.000 | 0.03 |
| tfidf_lr | 0.938 [0.907, 0.964] | 0.892 [0.808, 0.955] | 0.381 [0.295, 0.540] | 0.537 | 0.000 | 1.7 |
| modernbert | 0.907 [0.849, 0.951] | 0.914 [0.839, 0.970] | 0.831 [0.697, 0.922] | 0.878 | 0.000 | 23.5 |
| qwen3-1.7b-lora (rank 32, lr 2e-4, seed 0) | 0.907 [0.835, 0.957] | 0.822 [0.722, 0.907] | 0.815 [0.717, 0.976] | 0.963 | 0.000 | 464.7 |
| qwen3-1.7b-lora-r32-s2 (seed 1) | 0.914 [0.849, 0.960] | 0.838 [0.741, 0.921] | 0.925 [0.744, 0.991] | 0.951 | 0.000 | 498.4 |
| qwen3-1.7b-lora-r64 | 0.902 [0.833, 0.948] | 0.806 [0.702, 0.894] | 0.857 [0.732, 0.998] | 0.988 | 0.000 | 483.2 |
| qwen3-4b-qlora-r32 (0.444 epoch) | 0.903 [0.834, 0.951] | 0.889 [0.811, 0.950] | 0.688 [0.560, 0.980] | 0.902 | 0.000 | 1514.6 |
| claude-haiku | 0.912 [0.874, 0.946] | 0.329 [0.229, 0.431] | 0.590 [0.421, 0.784] | 0.915 | 0.000 | 856.2 |
| claude-sonnet | 0.866 [0.822, 0.905] | 0.522 [0.376, 0.667] | 0.811 [0.676, 0.907] | 1.000 | 0.000 | 1428.3 |
| claude-haiku-rubric | 0.900 [0.861, 0.934] | 0.785 [0.667, 0.880] | 0.769 [0.678, 0.882] | 0.988 | 0.000 | 891.8 |
| teacher: silver labels (Haiku + rubric, labelling run), 1,174 rows * | 0.947 [0.910, 0.975] | 0.950 [0.891, 0.989] | 0.995 [0.985, 1.000] | 1.000 | 0.000 | n/a |
| qwen3-1.7b-5shot | 0.533 [0.460, 0.599] | 0.223 [0.153, 0.302] | 0.226 [0.160, 0.326] | 0.073 | 0.066 | 677.6 |
| qwen3-1.7b-zeroshot | 0.000 (invalid) | 0.000 (invalid) | 0.000 (invalid) | 0.000 | 1.000 | 1904.9 |
| qwen3-0.6b-5shot | 0.000 (invalid) | 0.000 (invalid) | 0.000 (invalid) | 0.000 | 1.000 | 891.2 |
| qwen3-0.6b-zeroshot | 0.000 (invalid) | 0.000 (invalid) | 0.000 (invalid) | 0.000 | 1.000 | 1429.1 |
| qwen3-0.6b-5shot-lenient | 0.603 [0.542, 0.664] | 0.170 [0.124, 0.215] | 0.052 [0.030, 0.087] | 0.000 | 0.281 | 934.9 |
| qwen3-1.7b-5shot-lenient | 0.533 [0.460, 0.599] | 0.223 [0.153, 0.302] | 0.226 [0.160, 0.326] | 0.073 | 0.066 | 569.1 |
| qwen3-1.7b-zeroshot-lenient | 0.000 (invalid) | 0.000 (invalid) | 0.000 (invalid) | 0.000 | 1.000 | 1889.9 |
| qwen3-0.6b-zeroshot-lenient | 0.000 (invalid) | 0.000 (invalid) | 0.000 (invalid) | 0.000 | 1.000 | 1429.2 |

\* The teacher row is scored on the 1,174 gold rows that have a silver label, not all 1,200 (`results/teacher_vs_gold.json`, `eval/teacher_vs_gold.py`). It is not in `eval_summary.json`.

### The teacher against gold

The students were trained on silver labels, so the silver labels themselves are the reference for "how much of the teacher does a student keep". `eval/teacher_vs_gold.py` joins every gold row to the silver row of the same item and target (the join `train/build_data.py` uses, checked row by row against `gold.jsonl`) and scores the silver labels as one more system through `eval/metrics.score_system`: same metrics, same group bootstrap (1,000 draws, seed 13, leakage groups). 26 gold rows have no silver label (24 title rows that were dead-lettered in labelling, 2 posting rows; 5 of the 151 AI positives and 1 of the 200 eligibility rows are among them), so the teacher is scored on 1,174 rows: 146 AI and 42 GTM positives, 199 eligibility rows.

| Metric | Teacher on gold |
|---|---|
| AI-fit F1 | 0.947 [0.910, 0.975] (precision 0.971, recall 0.925) |
| GTM-fit F1 | 0.950 [0.891, 0.989] (precision 1.000, recall 0.905) |
| Eligibility macro-F1 | 0.995 [0.985, 1.000] |
| `not_eligible` recall | 1.000 |
| Reason macro-F1 | 0.744 |

What it shows, using the report's rule (a difference only when CIs do not overlap):

- **Fit: the trained students match the teacher.** Every trained local model's AI-fit and GTM-fit CI overlaps the teacher's. No student's point estimate is above the teacher's on either target. R is below the teacher on both targets, and so are Sonnet on AI fit and all three Claude API runs on GTM fit.
- **Eligibility: most students are below the teacher.** TF-IDF (upper bound 0.540), ModernBERT (0.922), LoRA seed 0 (0.976) and the 4B model (0.980) fall short of the teacher's lower bound 0.985. LoRA seed 1 and rank 64 overlap it. No student exceeds it, so there is nothing to explain by noise averaging out here; with a different seed or rank a student can come close to the teacher, and with seed 0 it does not.
- **The same model and rubric score differently in two harnesses.** The teacher (Haiku, rubric, labelling harness `silver-v2`) scores GTM-fit F1 0.950 against 0.785 [0.667, 0.880] for `claude-haiku-rubric` (Haiku, rubric appended to the eval prompt, structured outputs); the CIs do not overlap. The two runs differ in prompt, output format and batching, and the eval run is one draw. The cause was not investigated.

Why the teacher's agreement may be inflated, and what cannot be concluded:

- **Gold and silver share the rubric.** Both were labelled with the same rubric (same sha256); they differ in model (`claude-fable-5-2` against Haiku) and labelling prompt. The gold labeller never read silver files. High agreement is partly agreement on how to apply one rubric, not independent correctness.
- **The gold postings were sampled using silver eligibility.** Half of the Part 2 gold postings were drawn from postings whose silver eligibility was not `unknown`, with a quota per class (in the sampler of the private labelling repo). Rows where the teacher said a rare class are therefore over-represented, and rows where it missed one are under-represented, which favours the teacher's eligibility score. The size of this effect is unknown. The students are scored on the same rows, and they learned from the same labels, so the effect is not only the teacher's.
- **Not a paired comparison.** The students are scored on 1,200 rows and the teacher on 1,174; the 26 missing rows include 5 AI positives.
- **What cannot be concluded:** that any student is better than its teacher, that the teacher is right by human standards (gold is a Claude model), or that a student would stay close to the teacher on postings sampled without regard to silver labels.

**R (hand-written rules).** AI-fit precision 0.706 [0.605, 0.795], recall 1.000 [1.000, 1.000]: any AI/ML word in the title means yes. GTM-fit precision 0.857 [0.700, 0.967], recall 0.571 [0.415, 0.724]: it misses GTM-family wording. Reason macro-F1 0.515; invalid rate 0.000; p50 0.025 ms, p95 0.034 ms (CPU, `title_fits` only, batch 1). On GTM-fit, ModernBERT and TF-IDF beat R with non-overlapping CIs; the LoRA runs, the 4B QLoRA and Haiku with the rubric overlap it. On AI-fit, TF-IDF beats R; ModernBERT and Haiku overlap it. The CRM titles were recorded only after `title_fits` passed, and `origin=crm` holds most gold positives (125 of 151 AI, 38 of 42 GTM), so R's recall is biased upward and its true performance is probably lower than shown.

The Claude rows come from the clean rerun of 2026-12-03, where each row kind gets its own JSON schema (764 title rows, 436 posting rows, no invalid outputs). The first run forced title prompts into the posting schema; its predictions are kept locally in `results/preds/old-schema/` and are not reported.

**The two Claude runs show how much a single run moves.** Posting rows got an identical request in both runs, yet eligibility macro-F1 went from 0.881 to 0.811 for Sonnet and from 0.537 to 0.590 for Haiku. That is run-to-run variation at default temperature, on 200 rows, and it is about as large as the gaps between the top systems.

**The rubric changes the Claude comparison.** Haiku's GTM-fit F1 rises from 0.329 [0.229, 0.431] to 0.785 [0.667, 0.880]; those CIs do not overlap. Eligibility (0.590 to 0.769) and AI-fit (0.912 to 0.900) have overlapping CIs, so only the GTM change is claimed. Precision on GTM went from 0.227 to 0.838 (recall 0.595 to 0.738). `not_eligible` recall is 0.988 [0.955, 1.0], but the model predicts that class 111 times against 82 true cases (precision 0.730), and its `unknown` recall is 0.612. This is one run at default temperature, and the earlier pair of Claude runs moved by 0.05 to 0.07 in eligibility, so treat each value as one draw.

**Seed noise.** The two rank-32 runs share data, recipe and settings and differ only in the seed, so any gap between them is noise. AI-fit F1 is 0.907 and 0.914 and GTM-fit F1 0.822 and 0.838, all with heavily overlapping CIs. Eligibility macro-F1 is 0.815 [0.717, 0.976] and 0.925 [0.744, 0.991]: a gap of 0.110, with overlapping CIs, between identical recipes. The swing comes from a handful of rows in the two rare classes (5 gold rows each): `intl_sponsor_or_relocation` recall is 0.2 for seed 0 and 0.8 for seed 1, and `remote_global` recall 0.957 against 1.000. What this implies for every single-seed comparison in the report:

- **Rank 32 against rank 64.** Fit F1s are 0.907/0.914 against 0.902 (AI) and 0.822/0.838 against 0.806 (GTM). Eligibility is 0.815/0.925 against 0.857. All CIs overlap and rank 64 sits inside the seed spread, so rank 64 is neither better nor worse. The sweep's preference for rank 32 over 16 and 8 is likewise unconfirmed.
- **LoRA against ModernBERT.** On eligibility macro-F1 the LoRA runs span 0.815 to 0.925 against ModernBERT's 0.831, so the local models cannot be ranked on that column. Fit differences were already within CIs.
- **1.7B against 4B.** Even a like-for-like 4B comparison would need several seeds. This one is a single, shorter run (see below).
- Macro-F1 over five classes with two 5-row classes is the least stable column here. Prefer the fit F1s and `not_eligible` recall, which have far more rows behind them.
- Only one seed pair exists. It shows that seed noise is large, not how large; two draws do not give a variance estimate.

**Qwen3-4B QLoRA is not a like-for-like size comparison.** It was trained for 456 of 1,026 steps (0.444 epoch, 3.27M tokens) in 4-bit nf4, because the 160-minute time budget stopped it before the 750-step cap. Its fit F1s (AI 0.903, GTM 0.889) are within the 1.7B runs' CIs. Its eligibility macro-F1 is lower, 0.688, with a very wide CI [0.560, 0.980]: `uk_sponsorship` recall is 0 of 5, and it predicts `intl_sponsor_or_relocation` 9 times against 5 true rows. That is again rare-class noise, so the data say neither that 4B is worse nor that it is better. A fair test needs the full epoch and more than one seed. Its p50 is 1,514.6 ms (p95 5,180.9 ms) from the `generate()` timing at batch 1, about 3x the 1.7B models; the 4B model is not in the single-harness latency run.

Latency in the table above comes from the generation runs (`gen_preds`) and is not comparable across rows; the single-harness numbers are in the next subsection and in the Caveats. The `*-lenient` p50 values differ from the strict rows for the same model because they are separate timing runs (for example 1.7B 5-shot 569.1 ms against 677.6 ms).

**The untrained Qwen rows are a capability gap, not a format problem.** The lenient rerun stored the raw text (`results/preds/*-lenient.raw.jsonl`, git-ignored) and recorded why each strict parse failed (`parse` block in each `.meta.json`). Thinking mode was already off.

| System | Strict invalid | Lenient invalid | Strict failure causes (rows) |
|---|---|---|---|
| qwen3-1.7b-zeroshot | 1.000 | 1.000 | wrong keys 1,177; truncated 23 |
| qwen3-0.6b-zeroshot | 1.000 | 1.000 | wrong keys 1,200 (all code-fenced) |
| qwen3-1.7b-5shot | 0.066 | 0.066 | wrong keys 70; wrong enum 8; truncated 1 |
| qwen3-0.6b-5shot | 1.000 | 0.281 | code fence only 863; wrong keys 337 |

- The zero-shot outputs at both sizes are valid JSON with invented keys, so the model does not follow the label schema under this prompt. Lenient parsing recovers nothing.
- Only 0.6B 5-shot is partly a format effect: all 1,200 outputs are code-fenced, and stripping the fence recovers 863. The remaining 337 have wrong keys.
- 1.7B 5-shot is unchanged. Its scores are the same strict and lenient.
- The recovered 0.6B 5-shot rows are still poor (eligibility macro-F1 0.052, `not_eligible` recall 0.000), so the rerun does not change any ranking.
- The earlier zero-shot "0.000 (invalid)" rows are therefore "the model did not answer in the schema", not "the model cannot do the task if asked differently". A fine-tuned model has no such problem, which is the case for fine-tuning at this size.

### Other metrics (point estimates)

| System | AI precision / recall | GTM precision / recall | Reason macro-F1 [CI] | Eligible precision | Unknown rate (gold 0.425) | apply precision / recall |
|---|---|---|---|---|---|---|
| tfidf_lr | 0.888 / 0.993 | 0.902 / 0.881 | 0.730 [0.679, 0.772] | 1.000 | 0.710 | 0.636 / 1.000 |
| modernbert | 0.907 / 0.907 | 0.949 / 0.881 | 0.780 [0.728, 0.820] | 0.933 | 0.465 | 0.429 / 0.857 |
| qwen3-1.7b-lora | 0.913 / 0.901 | 0.968 / 0.714 | 0.716 [0.656, 0.764] | 0.964 | 0.460 | 0.438 / 1.000 |
| qwen3-1.7b-lora-r32-s2 | 0.914 / 0.914 | 0.969 / 0.738 | 0.714 [0.657, 0.762] | 0.969 | 0.445 | 0.467 / 1.000 |
| qwen3-1.7b-lora-r64 | 0.918 / 0.887 | 0.967 / 0.690 | 0.694 [0.636, 0.746] | 1.000 | 0.445 | 0.429 / 0.857 |
| qwen3-4b-qlora-r32 | 0.857 / 0.954 | 0.923 / 0.857 | 0.717 [0.658, 0.762] | 0.839 | 0.475 | 0.412 / 1.000 |
| claude-haiku | 0.931 / 0.894 | 0.227 / 0.595 | 0.439 [0.384, 0.488] | 0.630 | 0.120 | 0.545 / 0.857 |
| claude-sonnet | 0.952 / 0.795 | 0.480 / 0.571 | 0.392 [0.356, 0.422] | 0.882 | 0.310 | 0.800 / 0.571 |
| claude-haiku-rubric | 0.977 / 0.834 | 0.838 / 0.738 | 0.661 [0.611, 0.701] | 0.848 | 0.280 | 1.000 / 0.714 |
| qwen3-1.7b-5shot | 0.470 / 0.616 | 0.134 / 0.667 | 0.223 [0.200, 0.245] | 0.198 | 0.295 | 0.111 / 1.000 |

The gold unknown rate is 85 of 200 rows, or 0.425.

**Do not rank systems on `apply`.**

- `apply` is scored on very few positives. Haiku with the rubric has apply precision 1.000, but its CI is [0.0, 1.0] like the others. Every recall value is a multiple of 1/7, which suggests about 7 positives; that count is inferred, not checked.
- Every `apply` CI covers most of the range from 0 to 1. For example, ModernBERT's precision CI is [0.0, 1.0].

### Operating point at recall >= 0.95

Two versions. In both, the target is recall >= 0.95 per target role, and the question is the precision at that threshold.

**Chosen on gold (optimistic).** The threshold is picked on the gold set itself, so it fits the answers.

| System | AI Engineer precision | GTM Engineer precision |
|---|---|---|
| tfidf_lr | 0.917 | 0.213 |
| modernbert | 0.847 | 0.519 |
| qwen3-1.7b-lora (r32, seed 0) | 0.847 | 0.548 |
| qwen3-1.7b-lora-r32-s2 | 0.867 | 0.482 |
| qwen3-1.7b-lora-r64 | 0.854 | 0.460 |
| qwen3-4b-qlora-r32 | 0.873 | 0.342 |
| qwen3-1.7b-5shot | 0.359 | 0.125 |
| qwen3-1.7b-zeroshot | 0.371 | 0.106 |
| qwen3-0.6b-5shot | 0.324 | 0.101 |
| qwen3-0.6b-zeroshot | 0.471 | 0.104 |

The Claude rows have no operating point because the API gives no token probability. The untrained Qwen rows have values despite an `invalid_rate` of 1.000 because their operating point uses the teacher-forced probability of `yes`, which does not depend on JSON parsing.

**Chosen on valid (the honest version, `results/threshold_valid.json`).** The threshold is the highest `p_yes` with recall >= 0.95 on valid, then applied unchanged to gold. Valid labels are silver (Haiku): 60 AI and 17 GTM positives. Computed for three systems. Brackets are 95% group-bootstrap CIs with the threshold held fixed, so they leave out the noise from choosing it.

| System | Target | Gold precision | Gold recall [CI] | Rows predicted yes (gold positives) |
|---|---|---|---|---|
| tfidf_lr | AI Engineer | 0.922 | 0.934 [0.893, 0.972] | 153 (151) |
| tfidf_lr | GTM Engineer | 0.118 | 0.976 [0.923, 1.0] | 346 (42) |
| modernbert | AI Engineer | 0.992 | 0.821 [0.757, 0.884] | 125 (151) |
| modernbert | GTM Engineer | 0.125 | 1.000 [1.0, 1.0] | 336 (42) |
| qwen3-1.7b-lora (r32, seed 0) | AI Engineer | 1.000 | 0.735 [0.659, 0.804] | 111 (151) |
| qwen3-1.7b-lora (r32, seed 0) | GTM Engineer | 0.176 | 1.000 [1.0, 1.0] | 238 (42) |

- **AI:** recall on gold is below 0.95 for all three systems, by a lot for ModernBERT (0.821) and the LoRA model (0.735). The valid threshold does not transfer to gold; the cause was not investigated (a difference between silver and gold labels is one candidate). Precision is high because the threshold is conservative.
- **GTM: there is no trustworthy operating point yet.** Valid has 17 GTM positives, so recall >= 0.95 forces recall 1.0 and the threshold sits at the lowest-scoring valid positive. The thresholds land near zero (4.5e-4 for TF-IDF, 4.8e-5 for ModernBERT, 2.2e-3 for the LoRA model), valid precision is 0.026 to 0.056, and on gold the systems predict yes on 238 to 346 rows against 42 positives (precision 0.118 to 0.176). These numbers describe the failure of the method, not the models.
- **What would fix it:** more GTM positives in a threshold-selection set, and gold-quality labels there (silver labels are one model's guesses and valid is also used for tuning, see the notes in the JSON). Concretely, a separate gold-labelled development split that is never used for training, tuning or testing, or a smaller recall target such as 0.90 that does not round up to every positive.
- The gold-chosen table above should be read as the best case, the valid-chosen table as what deploying today would give.
- Not computed for rank 64, the second seed or the 4B model.

### Calibration (ECE)

ECE is pooled over both targets with 10 bins (`eval/calibration.py`, run by `make eval`). Reliability diagrams for the three trained local systems:

- [`results/plots/calibration_tfidf_lr.png`](results/plots/calibration_tfidf_lr.png)
- [`results/plots/calibration_modernbert.png`](results/plots/calibration_modernbert.png)
- [`results/plots/calibration_qwen3-1.7b-lora-final-r32-lr0.0002.png`](results/plots/calibration_qwen3-1.7b-lora-final-r32-lr0.0002.png)

The second-seed, rank-64 and 4B systems have ECE values but no plot (the plots were not redrawn). Seed 0 and seed 1 differ by 0.009 ECE, so differences of that size between local systems are noise. The untrained Qwen systems have ECE values but no plot, and the Claude systems have neither because the API gives no token probability. The `*-lenient` systems have the same ECE as their strict twins, because `p_yes` is teacher-forced and does not depend on parsing.

| System | ECE |
|---|---|
| tfidf_lr | 0.016 |
| modernbert | 0.024 |
| qwen3-1.7b-lora (r32, seed 0) | 0.024 |
| qwen3-1.7b-lora-r32-s2 | 0.015 |
| qwen3-1.7b-lora-r64 | 0.018 |
| qwen3-4b-qlora-r32 | 0.031 |
| qwen3-1.7b-5shot | 0.259 |
| qwen3-0.6b-5shot | 0.312 |
| qwen3-0.6b-zeroshot | 0.651 |
| qwen3-1.7b-zeroshot | 0.659 |

Most gold rows are negatives with low predicted probability, so ECE is dominated by the lowest bin. The middle bins hold few rows each, so the plots show a reliable lowest bin and noisy points above it.

### Slices

- **By `kind`:** 764 title rows and 436 posting rows.
- **By origin:** per-origin slices (crm, kaggle, public, reed, remote) are in `eval_summary.json`. Most origins have 0–5 positives per target, so only `origin=crm` (125 AI and 38 GTM positives) supports a comparison.
- **GTM-fit F1 on `origin=crm`:** ModernBERT 0.917, 4B QLoRA 0.889, TF-IDF 0.89, Haiku with rubric 0.857, LoRA seed 1 0.818, LoRA 0.80, rank 64 0.781, Sonnet 0.60, Haiku 0.37.
- **Non-English (`lang=non_en`, `eval/lang.py`):** 70 rows, 1 positive (AI target), 0 GTM positives. Too small to compare systems. The only usable statement is no false positives from the trained local models on the 69 negatives. The tagger's word list was tuned by reading gold titles, so recall on other data will be lower. Details in `docs/error-analysis.md`.

## What the numbers say

Differences whose CIs overlap are not claimed.

- **ModernBERT against the LoRA model on fit.**
  - AI-fit F1 is the same, 0.907 for both.
  - GTM-fit F1 is 0.914 against 0.822, but the CIs overlap ([0.839, 0.970] against [0.722, 0.907]). Read this as "ModernBERT is at least as good", not "better".
  - The difference comes from recall: on GTM, the LoRA model catches 0.714 of positives and ModernBERT 0.881.
- **Latency.** One harness, `eval/latency.py`: HF transformers and PyTorch eager, batch 1, greedy, the same 100 gold rows for every system (64 titles and 36 postings), 5 warm-up calls. The timed unit is a gold row to a parsed label (prompt build, tokenisation, forward or `generate()`, decode, parse). It is not a serving stack.

  | System | Warm p50 ms | Warm p95 ms | Cold start median s [min, max] | Peak VRAM GB |
  |---|---|---|---|---|
  | tfidf_lr (CPU) | 1.6 | 3.2 | 1.91 [1.72, 2.60] | n/a |
  | modernbert | 27.3 | 33.6 | 7.39 [7.08, 9.89] | 1.15 |
  | qwen3-1.7b-lora (r32, seed 0, merged) | 488.2 | 1,575.2 | 12.63 [8.82, 13.83] | 4.07 |
  | qwen3-1.7b 5-shot (untrained) | 721.3 | 1,432.1 | 6.89 [6.86, 9.58] | 4.07 |

  - ModernBERT is about 18x faster than the LoRA model at p50 (27.3 against 488.2 ms) and about 47x at p95, because the LLM has a long tail (p95 3.2x its p50, against 1.2x for ModernBERT). TF-IDF is another 17x below ModernBERT on CPU.
  - Cold start is load plus first answer in a fresh process, 3 repeats. Repeats 2 and 3 read weights from the OS page cache, so a first-ever load may be slower. The LoRA figure includes the adapter merge.
  - The 5-shot row produced 9 invalid outputs in 100 rows under this harness's strict parser.
  - The earlier single cold-start measurements (ModernBERT 93 ms, LoRA 4,170 ms) used a different definition and are superseded; do not compare them with the table.
  - Not in the harness: rank 64, the second seed, the 4B model (p50 1,514.6 ms from the generation run, a different measurement), Claude (API round trip, p50 891.8 ms for Haiku with the rubric, at concurrency 4) and any serving stack. Whether vLLM or llama.cpp narrows the 18x is unknown.
  - The direction is clear and the ratio is specific to this stack. Picking the encoder is a better story than forcing an LLM.
- **Eligibility.**
  - ModernBERT 0.831 [0.697, 0.922], LoRA 0.815 [0.717, 0.976] and Sonnet 0.811 [0.676, 0.907] all overlap.
  - Sonnet scored 0.881 on the same requests in the first run, so its single-run value is not stable enough to rank it against the local models.
  - There are only 200 rows, and just 10 of them are in the two rare classes. Per-class recall for those two classes rests on 5 rows each, so ignore it.
- **The LoRA models are best at recalling `not_eligible`.**
  - Recall is 0.963 [0.908, 1.0] (seed 0), 0.951 [0.887, 0.990] (seed 1) and 0.988 [0.957, 1.0] (rank 64), against ModernBERT's 0.878 [0.797, 0.949] and 4B QLoRA's 0.902 [0.810, 0.961]. All three 1.7B LoRA runs are above ModernBERT, which is consistent across seeds and rank; only the rank-64 CI separates from ModernBERT's. Read it as suggestive but better supported than before. The error analysis agrees: ModernBERT misses 9 of 9 explicit cues where the seed-0 LoRA model misses 3.
  - It matters most for `apply`, because a missed `not_eligible` wastes an application.
  - Sonnet is higher still (1.000), but partly because it predicts `not_eligible` 104 times against 82 true cases.
- **TF-IDF is a strong fit baseline.**
  - It leads on AI-fit F1 (0.938) and is level with ModernBERT on GTM (0.892).
  - Its eligibility is very weak (0.381; `not_eligible` recall 0.537), because it predicts `unknown` for 71% of postings.
  - Fit from titles is mostly lexical. Eligibility needs context, such as negation or "required" against "desirable".
- **Claude without the rubric is weak on GTM fit** (Haiku 0.329, Sonnet 0.522).
  - Haiku over-predicts GTM (precision 0.227). Sonnet under-predicts AI (recall 0.795).
  - The correct title schema did not change this: GTM F1 was 0.365 and 0.556 in the first run.
  - **Tested for Haiku:** putting the rubric in the system prompt lifts GTM-fit F1 to 0.785 [0.667, 0.880], with the non-overlapping CI. This supports the hypothesis that Claude was applying its own idea of "GTM Engineer" rather than my levels and role-family rules. It is not tested for Sonnet.
  - Consequence for the local-vs-Claude question: the fair Claude reference for GTM is `claude-haiku-rubric`. Against it, ModernBERT (0.914 [0.839, 0.970]), TF-IDF (0.892) and the LoRA model (0.822) all have overlapping CIs. The claim "local models beat Claude on GTM" is not supported. The supported claim is "a small local model matches a prompted Haiku at about 1/33 of the p50 latency (27.3 ms on the single local harness against an 891.8 ms API round trip; different harnesses) and with no per-call cost, but the prompted model needs no training data".
  - The rubric is my labelling rules, which were also used to build the silver and gold labels. So this run measures how well Haiku follows that rubric, which is partly an agreement with the labeller's family, not independent quality.
- **Haiku's eligibility is poor without the rubric** (0.590).
  - It labels 130 postings `not_eligible` when 82 truly are, and its `unknown` recall is 0.271.
  - Sonnet is much closer on `unknown`: its recall is 0.729.
  - With the rubric Haiku scores 0.769 [0.678, 0.882]. The CI overlaps the no-rubric run and the local models, so this is not claimed as a gain. It now predicts `not_eligible` 111 times, and `unknown` recall is 0.612.
- **Untrained Qwen cannot do the task under this prompt** at 0.6B or 1.7B, with strict or lenient parsing. Best case is 1.7B 5-shot at AI-fit F1 0.533, GTM 0.223 and `not_eligible` recall 0.073. The gap to the LoRA model is large (non-overlapping CIs on every column).
- **Sweep.** At 0.25 epoch, rank 32 > rank 16 > rank 8 at both learning rates, from a single seed. At the full epoch, rank 64 and the second seed do not show a rank effect (see Results, Seed noise). The sweep ordering should be read as one draw.
- **Seeds.** One seed pair shows eligibility macro-F1 moving by 0.110 with identical settings. Every other single-run comparison among the local models (rank 32 against 64, LoRA against ModernBERT, 1.7B against 4B) lies within that spread and is not claimed.
- **Operating points.** The gold-chosen thresholds flatter every system. Chosen on valid, AI recall on gold drops to 0.934 (TF-IDF), 0.821 (ModernBERT) and 0.735 (LoRA), and the GTM thresholds are unusable.

## Error analysis

Claude read all 103 error rows from ModernBERT (53) and the LoRA model (50); I have not re-read them yet. The full write-up, with classes and counts, is in [`docs/error-analysis.md`](docs/error-analysis.md). It contains no descriptions, evidence or titles from the private origins. Summary:

- **Fit:** 35 errors for ModernBERT and 41 for the LoRA model; 25 rows are wrong on both. The largest classes are GTM-family wording missed (12 rows; LoRA 11, ModernBERT 5), AI roles with unconventional wording missed (11), freelance "AI trainer" annotation gigs predicted yes (9 rows, all from the remote origin, so one repeated pattern), and AI or GTM keywords in a title for a different role (9; ModernBERT 8, LoRA 3).
- **The one clean systematic error:** DevOps/MLOps-led titles are predicted `reject_family` by both models, while gold says yes for the AI-qualified ones (5 rows, all shared).
- **Eligibility:** 18 errors for ModernBERT and 10 for the LoRA model. ModernBERT misses 9 of 9 explicit "not eligible" cues where the LoRA model misses 3, which matches the `not_eligible` recall gap. Hypothesis, not tested: mean pooling dilutes a one-sentence cue in a long posting.
- **Gold doubts:** 4 of the 72 distinct error rows look like gold mistakes to Claude (about 6%, a lower bound). Label noise does not explain the gap between models.

## Bugs found and fixed

`is_posting` checked whether the `eligibility` key existed. Gold stores `eligibility` on every row, with null on title rows. As a result:

- Every title answer was marked invalid.
- Eligibility was scored on 1,000 rows whose gold value was null.

This is fixed, and all numbers above come after the fix. The Claude systems were rerun after the fix (see Results).

## Caveats and threats to validity

- **Gold is not human.** See Task and data. No human-agreement ceiling was measured.
- **Small, rare classes.**
  - Eligibility is scored on 200 rows. `uk_sponsorship` and `intl_sponsor_or_relocation` have 5 rows each, so per-class metrics for them are noise.
  - In training, real `uk_sponsorship` amounts to 26 silver rows from 4 companies.
- **GTM has only 42 positives** in gold, so GTM CIs are wide.
- **Untrained Qwen is measured under one prompt.** The lenient rerun shows the failures are wrong keys, not format, but a different prompt or constrained decoding could change that. Constrained decoding was not tried.
- **Claude rows.**
  - Two identical posting requests gave eligibility scores 0.07 apart for Sonnet (see Results), so treat each Claude number as one draw.
  - The two no-rubric runs did not see the rubric. Only Haiku has a rubric run; Sonnet with the rubric was not run (budget: $4.28 of $5 spent).
  - Each Claude result is a single run at default temperature.
- **Latency harness limits.** `eval/latency.py` puts TF-IDF, ModernBERT, the seed-0 LoRA model and 1.7B 5-shot on one harness (same 100 rows, batch 1, HF transformers, PyTorch eager). That resolves the old like-for-like problem among those four. It does not cover:
  - Claude (API round trip at concurrency 4), rank 64, the second seed or the 4B model.
  - A serving stack. No vLLM or llama.cpp server was used (not done), so the LLM latency is likely pessimistic and the ratio is specific to this stack.
  - Statistical power: 100 rows, a single measured pass, and p95 on 100 values is the 5th-slowest row.
  - Cold start: 3 repeats, 2 of them from the OS page cache.
- **Operating-point thresholds.** The gold-chosen precision at recall 0.95 is optimistic. The valid-chosen version exists for three systems only, uses silver labels, and valid also tuned the models, so it is not independent. GTM has no trustworthy operating point (17 valid positives).
- **The train prior was shifted** by easy-negative downsampling, so ECE is not comparable with a model trained on the natural prior.
- **Selection is coarse.** The sweep used 0.25 epoch, one seed and a 600-row valid subset. Rank 64 at the full epoch did not separate from rank 32 (within the seed spread). A learning rate above 2e-4 is untested.
- **Seeds: two draws exist for rank 32, one for everything else.** Eligibility macro-F1 differs by 0.110 between the two rank-32 seeds. This is not a variance estimate.
- **Qwen3-4B is a partial-epoch run.** 0.444 epoch, 4-bit, one seed, stopped by the time budget, so it is not a size comparison.
- **Error analysis was read by Claude**, not me, and most descriptions were skimmed (see Error analysis).
- **Non-English slice is 70 rows with 1 positive.** It supports no comparison.
- **Possible leakage.**
  - 126 train postings have a title identical to a test title item (counted in `docs/phase0.md`).
  - 24 gold title pairs have no silver label, and 2 posting pairs have none either (26 in all; `results/teacher_vs_gold.json`). The teacher row is scored without them.
  - 10 titles contain U+FFFD because of source encoding.
- **R is biased in its favour.** The CRM titles were recorded only after `title_fits` passed, and `origin=crm` holds most gold positives (125 of 151 AI, 38 of 42 GTM), so R's recall is biased upward and its true performance is probably lower than shown. On `origin=crm`, R has AI-fit F1 0.856 (recall 1.000) and GTM-fit F1 0.698 (recall 0.579). The other origins have 0 to 16 positives each, too few to compare.

## What I'd do next

1. **An unbiased R baseline:** score the rule on titles that were not pre-filtered by it.
2. **More seeds** (at least 3 per recipe) before any ranking of local models, since one seed pair moved eligibility macro-F1 by 0.110.
3. **A full-epoch Qwen3-4B run**, with more than one seed, to make the size comparison fair.
4. **A GTM operating point:** a gold-labelled development split with more GTM positives, used only to choose thresholds.
5. **A real serving stack** (vLLM or llama.cpp) for all local models, plus the missing systems in the latency harness (rank 64, 4B).
6. **A human-labelled subset** to measure the label-noise ceiling against the Claude gold labels, and my own read of the error classes.
7. **Sonnet with the rubric in the prompt.** About $2.26 on the no-rubric price; $0.72 of the $5 cap remains, so it needs a larger budget.
8. **Constrained decoding** for the untrained Qwen systems, to test whether a schema grammar rescues them.

## Appendix: ops log

Hardware: RTX 5060 Laptop with 8 GB VRAM, under WSL2 (Ubuntu), with WSL memory capped at 10 GB. The full incident log is in `docs/phase0.md`.

- **GPU mapping error.**
  - On the first queue, generation failed for four local systems with `CUDA driver error: device not ready / Failed to create GPU mapping`.
  - Fix: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` and batch 4 (`eval/gpu_queue.sh`).
  - Training and evaluation run in separate processes, because reloading a model in the training process hits the same error.
- **Low-memory stops.**
  - On 2026-12-03 the Claude Code low-memory guard stopped jobs six times, mostly as models were loading.
  - Cause: the WSL VM did not return freed RAM to Windows.
  - Fix used: run `drop_caches=3` and `compact_memory` as root, then restart. The queues are resumable.
  - Long-term fix: enable WSL `autoMemoryReclaim`.
- **Training throughput.** With length grouping and easy-negative downsampling, the seed-0 rank-32 run trained at about 1,296 tokens/s: the full epoch took 5,597 s (93 min). The later full-epoch runs were slower, 1,025 tokens/s for rank 64 (7,080 s) and 971 tokens/s for the second seed (7,469 s). The cause was not investigated, so wall-clock times across runs are not a speed comparison. The 4B QLoRA run managed 349 tokens/s.
- **Low-memory-guard kills on 2026-12-09.** Two more, both restarted with my approval for that run only, after checking free RAM:
  - Around 20:2x (queue A): another session's job was holding RAM and VRAM.
  - 21:58 (queue B, during the valid-set LoRA load): free RAM was 0.6 GB because the WSL VM held about 10 GB of page cache and no job competed for it.
  - After the second kill, a root loop ran `drop_caches=1` and `compact_memory` every 2 minutes while the queue was alive. The queue then ran overnight without another kill. This is a workaround; the WSL `autoMemoryReclaim` fix is still to do.
- **4B generation: cuBLAS error.** Gold generation for `qwen3-4b-qlora-r32` failed once with `CUBLAS_STATUS_EXECUTION_FAILED` (a `cublasSgemm` call). The queue's automatic retry resumed from the partial file at row 1,084 of 1,200 and finished. The scored predictions are the 1,200 rows with 0 invalid outputs, but the cause of the error is unknown.
