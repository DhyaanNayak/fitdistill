# FitDistill: do you need an LLM to filter job postings?

I filter job postings for two roles (AI Engineer, GTM Engineer) and need visa sponsorship. For each posting two things matter: is the title a fit, and am I eligible to apply? I labelled data with Claude and trained small local models on it (TF-IDF + logistic regression, ModernBERT-base, Qwen3 with LoRA), then scored them against Claude Haiku and Sonnet on 1,200 held-out gold rows.

## Findings

- A 149M ModernBERT matches the fine-tuned 1.7B Qwen on role fit and is about 18x faster at p50 on one harness (27.3 ms against 488.2 ms; HF transformers, batch 1, not a serving stack).
- TF-IDF is strong on title fit and weak on eligibility (it answers `unknown` for 71% of postings).
- Claude's low GTM score was mostly a prompt problem: with my labelling rubric in the prompt, Haiku's GTM-fit F1 goes from 0.329 to 0.785.
- Seed noise is as large as most gaps between the local models. Two identical rank-32 LoRA runs that differ only in seed give eligibility macro-F1 0.815 and 0.925.
- The hand-written title rule (R) is beaten on GTM fit by ModernBERT and TF-IDF (non-overlapping CIs) and on AI fit by TF-IDF. Its AI precision is 0.706 (any AI/ML word passes) and its GTM recall is 0.571. R is biased in its favour: the CRM titles were recorded only after the rule passed them, so its true performance is probably lower than shown.
- The gold labels come from a Claude model (`claude-fable-5-2`), not a human, so every score is agreement with that labeller.

| System | AI-fit F1 | GTM-fit F1 | Eligibility macro-F1 | p50 ms |
|---|---|---|---|---|
| R (hand-written rules, fit only) | 0.827 [0.754, 0.886] | 0.686 [0.542, 0.800] | n/a | 0.03 ‡ |
| tfidf_lr | 0.938 [0.907, 0.964] | 0.892 [0.808, 0.955] | 0.381 [0.295, 0.540] | 1.6 |
| modernbert | 0.907 [0.849, 0.951] | 0.914 [0.839, 0.970] | 0.831 [0.697, 0.922] | 27.3 |
| qwen3-1.7b LoRA r32, seed 0 | 0.907 [0.835, 0.957] | 0.822 [0.722, 0.907] | 0.815 [0.717, 0.976] | 488.2 |
| qwen3-1.7b LoRA r32, seed 1 | 0.914 [0.849, 0.960] | 0.838 [0.741, 0.921] | 0.925 [0.744, 0.991] | not in harness |
| qwen3-4b QLoRA r32 (0.444 epoch) | 0.903 [0.834, 0.951] | 0.889 [0.811, 0.950] | 0.688 [0.560, 0.980] | not in harness |
| claude-haiku (no rubric) | 0.912 [0.874, 0.946] | 0.329 [0.229, 0.431] | 0.590 [0.421, 0.784] | 856.2 † |
| claude-sonnet (no rubric) | 0.866 [0.822, 0.905] | 0.522 [0.376, 0.667] | 0.811 [0.676, 0.907] | 1428.3 † |
| claude-haiku-rubric | 0.900 [0.861, 0.934] | 0.785 [0.667, 0.880] | 0.769 [0.678, 0.882] | 891.8 † |

Cells are point estimates with 95% bootstrap CIs that resample leakage groups. I claim a difference only when the CIs do not overlap; most differences between local models do not clear that bar. p50 is warm latency per row. Local rows come from one harness (`eval/latency.py`: HF transformers, batch 1, the same 100 gold rows); seed 1 and the 4B model were not run in it. † API round-trip p50 from each system's own run (concurrency 4), not the same harness. ‡ CPU timing of `title_fits` alone, batch 1. Untrained Qwen3-0.6B and 1.7B, zero-shot and 5-shot, are not in the table: strict parsing gives an invalid-output rate of 1.000 for three of the four, and lenient parsing does not rescue them (REPORT.md has the rows). Full results, caveats and threats to validity are in [`REPORT.md`](REPORT.md); the error analysis is in [`docs/error-analysis.md`](docs/error-analysis.md); the story is in [`docs/blog-post.md`](docs/blog-post.md).

## Layout

```
docs/       phase notes, error analysis, blog post
phase0/     environment setup and smoke tests (WSL2 laptop)
rules/      hand-written rules baseline (R)
train/      data build, label format, LoRA training, sweep
baselines/  TF-IDF + LR, ModernBERT, Claude API systems (write results/preds/<system>.jsonl)
eval/       gen_preds.py (Qwen systems), run.py (scoring), metrics.py, calibration.py, errors.py, lang.py,
            threshold.py, latency.py, gpu_queue.sh and gpu_queue_extras.sh (GPU queues that produce the reported predictions)
tests/      pytest
results/    JSON, tables and plots; results/preds/ is git-ignored
data/       git-ignored except README.md and MANIFEST.json
```

Data collection and silver labelling (Claude Haiku) ran on another machine and are not in this repo. The training files are built from that dataset by `train/build_data.py`.

## Setup (WSL2, one 8 GB GPU)

```bash
# from Windows
wsl -d Ubuntu -- bash /mnt/c/SN/fitdistill/phase0/setup_env.sh          # venv in ~/.venvs/fitdistill
wsl -d Ubuntu -- bash /mnt/c/SN/fitdistill/phase0/run.sh -m pytest tests -q
```

`run.sh` runs `python` inside the venv with the arguments you give it. The venv, Hugging Face cache and model outputs (`~/fitdistill-outputs`) live on WSL's native filesystem. The Claude API systems read `ANTHROPIC_API_KEY`, which `phase0/run_api.sh` exports from the git-ignored `.env`.

## Reproducing

The dataset, gold set and prediction files are private and git-ignored, so a clone has none of them. With them in place:

```bash
# inside WSL, venv active, from the repo root
python train/build_data.py data/2026-12-01/fitdistill-dataset         # -> data/build/, data/MANIFEST.json
bash phase0/run.sh train/train_lora.py --run-name r16-lr2e-4 --rank 16 --lr 2e-4 --epochs 1.0   # metrics -> results/train_<run_name>.json
bash phase0/run.sh train/sweep.py                                          # rank x lr at 0.25 epoch, resumable
bash eval/gpu_queue.sh && bash eval/gpu_queue_extras.sh               # predictions: GPU, resumable
make eval                                                             # rescore every system -> results/eval_table.md, results/eval_summary.json
make test
```

`make` needs the venv active (`source ~/.venvs/fitdistill/bin/activate`), and `run.sh` cannot start it. From Windows: `wsl -d Ubuntu -- bash -c "source ~/.venvs/fitdistill/bin/activate && make -C /mnt/c/SN/fitdistill eval"`. Claude predictions come from `baselines/claude_api.py`. `make eval` does not generate predictions.

## Licence

The code is MIT licensed (see `LICENSE`). The licence covers the code and the result files in this repository only. It does not cover the data: the datasets, gold labels and per-row predictions are private and not shipped (see `data/README.md`).
