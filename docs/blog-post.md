# Do you need an LLM to filter job postings? A small-model test on an 8 GB laptop GPU

Every number here is in [`REPORT.md`](../REPORT.md).

## The question

The filter looks at jobs in two roles (AI Engineer and GTM Engineer). For each job it gives two answers: is the title a fit, and is the posting open to applicants who need visa sponsorship (UK sponsorship, remote worldwide, international sponsor or relocation, not eligible, or unknown)? An application is worth making when the first is yes and the second is not "not eligible".

I had a hand-written title rule (R) and I could call a frontier model on every posting. The question was how much of Claude's quality a small model keeps when it runs on an 8 GB laptop GPU, at what latency and cost, and whether an LLM is needed at all.

## The setup

- **Labels.** Claude Haiku labelled rows from public job-title datasets, a Kaggle postings set, a UK listings API, my own CRM titles and a few synthetic hard cases. Training uses 16,407 rows after dropping most easy negatives.
- **Gold set.** 1,200 rows (764 titles, 436 postings) held out by group. Fit is scored on all of them; eligibility on the 200 rows that have an eligibility label. **The gold labels were made by a Claude model, not a human**, so every score is agreement with that labeller.
- **Systems.** TF-IDF plus logistic regression; ModernBERT-base (149M encoder, fine-tuned); Qwen3-1.7B with LoRA; untrained Qwen3-0.6B and 1.7B; Qwen3-4B QLoRA; Claude Haiku and Sonnet, and Haiku with my labelling rubric in the prompt.
- **Statistics.** 95% bootstrap intervals that resample groups. I claim a difference only when the intervals do not overlap.

## What I found

**1. A 149M encoder matches a fine-tuned 1.7B LLM on fit.** AI-fit F1 is 0.907 for both. GTM-fit F1 is 0.914 [0.839, 0.970] for ModernBERT against 0.822 [0.722, 0.907] for the LoRA model; those intervals overlap, so the honest reading is "at least as good", not "better". On one harness (HF transformers, batch 1, the same 100 rows) the encoder's p50 latency is 27.3 ms against 488.2 ms for the LoRA model, about 18x, and p95 is 33.6 ms against 1,575 ms. Cold start (load plus first answer in a fresh process) is 7.4 s against 12.6 s. This is not a serving stack: vLLM or llama.cpp was not tried, so the ratio is specific to this setup.

**2. TF-IDF is hard to beat on title fit and useless on eligibility.** It leads AI-fit F1 (0.938) and ties ModernBERT on GTM (0.892), but scores 0.381 on eligibility because it answers "unknown" for 71% of postings. Fit from a title is mostly lexical; eligibility depends on negation and context.

**3. Claude's poor GTM score was mostly my prompt.** Zero-shot Haiku scored GTM-fit F1 0.329 and Sonnet 0.522. I guessed that Claude was applying its own idea of the role, so I reran Haiku with my rubric in the system prompt. GTM-fit F1 went to 0.785 [0.667, 0.880] (the intervals do not overlap), at a cost of $0.114. Eligibility moved from 0.590 to 0.769 but the intervals overlap, so I do not claim it. Against the rubric run the local models' GTM intervals all overlap: no ordering. The supported statement is that a small local model matches a prompted Haiku, at about 1/33 of its p50 latency (27.3 ms locally against an 891.8 ms API round trip, so not the same harness) and no per-call cost, but it needs training data and the prompted model does not. The rubric also produced the labels, so this measures how well Haiku follows my rules, not independent quality. Sonnet with the rubric was not run (budget).

**4. The untrained small Qwen models fail on capability, not formatting.** Both untrained sizes had an invalid-output rate of 1.000 under strict JSON parsing. I reran them storing raw text and parsing leniently. Zero-shot stays at 1.000 at both sizes: valid JSON with keys I did not ask for. Only 0.6B 5-shot was partly a format effect (code fences; 1.000 down to 0.281), and its scores are still poor. 1.7B 5-shot is unchanged at 0.066. Untrained, these models do not follow the label schema under this prompt. Constrained decoding was not tried.

**5. Seed noise is as large as most of the gaps between local models.** I trained the same rank-32 LoRA recipe twice, changing only the seed. Eligibility macro-F1 came out 0.815 and 0.925, on the same data and settings, with overlapping intervals. The swing is a few rows in two classes with 5 gold rows each. So I do not claim anything from single-run comparisons among the local models: rank 32 against rank 64 (rank 64 sits inside the seed spread), LoRA against ModernBERT, or 1.7B against 4B.

Qwen3-4B QLoRA scored like the 1.7B models on fit (AI 0.903, GTM 0.889) and lower on eligibility (0.688, interval [0.560, 0.980]), but it trained for only 0.444 of an epoch in 4-bit, with one seed, so it is not a size comparison. It is about 3x slower at p50 (1,514.6 ms).

One result is stable across seeds and rank: all three 1.7B LoRA runs recall 0.951 to 0.988 of `not_eligible` postings, against ModernBERT's 0.878. Only the rank-64 interval separates, so it is suggestive. In the error analysis ModernBERT misses 9 of 9 explicit "not eligible" cues where the first LoRA model misses 3.

**6. I have no trustworthy GTM operating point.** I chose the threshold that gives recall 0.95 on the validation set and applied it to gold. For AI, recall on gold fell to 0.934 (TF-IDF), 0.821 (ModernBERT) and 0.735 (LoRA). For GTM the validation set has only 17 positives, labelled by Haiku, so the threshold collapses to near zero and the models flag 238 to 346 gold rows against 42 positives (precision 0.12 to 0.18). Picking the threshold on gold, as I first did, is optimistic. Fixing this needs a gold-labelled development split with more GTM positives.

**7. The hand-written rule fails where I expected.** R scores AI-fit F1 0.827 [0.754, 0.886] with recall 1.000 and precision 0.706, because any AI/ML word in a title passes. On GTM it scores 0.686 [0.542, 0.800] with recall 0.571, because it misses GTM-family wording. ModernBERT and TF-IDF beat it on GTM with non-overlapping intervals; on AI only TF-IDF does.

## What the errors look like

Claude read all 103 error rows from the two trained models for me, skimming long postings. I have not re-read them yet. The biggest groups are GTM and AI titles with unusual wording, and freelance "AI trainer" annotation gigs predicted as fits. DevOps/MLOps-led titles are the one clean systematic error. About 6% of the 72 distinct error rows look like gold mistakes, so label noise does not explain the gap between models. Details: [`docs/error-analysis.md`](error-analysis.md).

## Limits

- Gold labels come from a Claude model, and so do the training labels. Agreement is probably higher than it would be against human labels. No human-agreement ceiling was measured.
- 1,200 gold rows, 42 GTM positives, 200 eligibility rows, and 5 rows each in two eligibility classes. The `apply` decision rests on about 7 positives, and its intervals cover most of 0 to 1.
- Each result is a single run, apart from one LoRA seed pair. Two identical Claude runs moved eligibility by 0.05 to 0.07.
- Reliability diagrams exist for the three trained local models. ECE is 0.016 (TF-IDF), 0.024 (ModernBERT) and 0.024 (LoRA), but most rows are negatives in the lowest bin, and the two LoRA seeds differ by 0.009.
- The non-English slice is 70 rows with 1 positive, which supports no comparison.
- The hand-written rule (R) is scored on fit only, and its numbers are flattered: the CRM titles were recorded only after the rule passed them, and the CRM holds most gold positives (125 of 151 AI, 38 of 42 GTM). Its true performance is probably lower than shown.

## Takeaways

- For a narrow classification task with a few thousand labels, try a small encoder before an LLM. Here it matched a fine-tuned 1.7B model on fit at about 1/18 of the p50 latency in one HF harness.
- Before you compare against a frontier model, put your labelling rules in its prompt. My first comparison understated Claude on GTM by about 0.46 F1.
- Report intervals and refuse to rank anything that overlaps. Most of the headline gaps in this project are inside the noise, and one extra seed showed the same recipe moving eligibility by 0.11.
- Choose your threshold on data that is not the data you score on, and check that the set you choose it on has enough positives.
- If a model produces invalid output, store the raw text before you decide why.

Code and results tables are in the repository; `make eval` rescores every system, given the private gold and prediction files.
