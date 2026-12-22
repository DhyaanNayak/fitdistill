# FitDistill

Do you need an LLM to filter job postings? I tested two decisions from my own job search. Does the title fit an AI Engineer or go-to-market (GTM) Engineer role? Does the posting suggest I can apply given that I need visa sponsorship?

**ModernBERT took 27.3 ms per row versus 488.2 ms for fine-tuned Qwen3-1.7B** on the same laptop GPU, about an 18× speedup at median latency. Both scored 0.907 F1 on AI fit. On GTM fit, ModernBERT scored 0.914 and Qwen scored 0.822. These scores measure agreement with Claude on 1,200 held-out rows. The confidence intervals overlap and the experiment doesn't establish equivalence.

[Run the CPU demo](#run-the-cpu-demo) · [Read the report](REPORT.md) · [Explore the errors](docs/error-analysis.md)

![GTM-fit F1 against median latency on a log scale. TF-IDF scores 0.892 at 1.6 ms, ModernBERT 0.914 at 27.3 ms and fine-tuned Qwen3-1.7B 0.822 at 488.2 ms.](results/plots/readme/quality_vs_latency.png)

The [latency benchmark](eval/latency.py) timed warm predictions on the same 100 rows, one at a time. ModernBERT and Qwen used Hugging Face Transformers. The rule (R) measures only the CPU title check. Hollow markers show Claude API round trips from separate runs with four concurrent requests.

## What changed my mind

- **A simple model went a long way on titles.** TF-IDF with logistic regression scored 0.938 F1 on AI fit and 0.892 on GTM fit. For eligibility it predicted `unknown` on 71% of the labelled subset and scored 0.381 macro-F1, compared with 0.831 for ModernBERT.
- **The prompt changed the comparison.** When I gave Claude Haiku the labelling rubric, its GTM-fit F1 rose from 0.329 to 0.785. I didn't run the same comparison for Sonnet.
- **One training run could change the apparent winner.** Two rank-32 Qwen3-1.7B LoRA runs differing only in seed scored 0.815 and 0.925 eligibility macro-F1. That puts ModernBERT between the two.

[Role-fit confidence intervals](results/plots/readme/fit_f1.png) · [Eligibility confidence intervals](results/plots/readme/eligibility.png) · [Full evaluation table](results/eval_table.md)

## Run the CPU demo

From the repository root, use a fresh Python 3.12 virtual environment. These commands need no GPU, API key or private data.

```bash
python -m pip install ".[test,demo,plots]"
python -m pytest tests -q
python -m demo.run
python eval/readme_figures.py
```

The demo trains TF-IDF classifiers on 45 fictional postings and tests them on 15 more. It checks each title against both roles, predicts one of five eligibility classes and prints a Markdown results table.

The chart command separately redraws the three figures in [results/plots/readme](results/plots/readme/) from the committed [evaluation summary](results/eval_summary.json) and [timings](results/latency.json). Recomputing the original scores requires private data and predictions.

## How I evaluated the models

Claude Haiku supplied training labels. I grouped title records by normalised title and postings by normalised company before splitting, keeping all groups containing evaluation examples out of training. After downsampling easy negatives, 16,407 training rows remained.

The same title can still appear in different company groups or in both a posting and a title record. This may inflate fit scores. The [title overlap audit](data/README.md#title-overlap) needs the private splits to quantify the effect.

I compared [hand-written rules](rules/), [TF-IDF, ModernBERT and Claude](baselines/) and [Qwen3 with LoRA and QLoRA](train/). The [scoring code](eval/metrics.py) resamples whole groups to estimate 95% bootstrap confidence intervals.

| Task | Held-out evidence | Main limitation |
|---|---|---|
| Role fit | 1,200 rows across both targets, with 151 AI positives and 42 GTM positives | Most positives came from titles already screened by the hand-written rule, which can inflate its apparent recall. |
| Eligibility | 200 labelled rows out of 436 full postings | Only five examples each cover UK sponsorship and international sponsorship or relocation. |

The reference labels came from `claude-fable-5-2`. Both labellers belong to the same model family, and I haven't measured agreement with human reviewers. The GTM validation split had just 17 positives, too few to select a reliable threshold for 95% recall. I wouldn't use this filter to discard applications automatically.

For the related problem of checking UK employers against the sponsor register, see [WorkRight](https://github.com/DhyaanNayak/WorkRight).

## Original training workflow

The [dataset notes](data/README.md) describe the private inputs. Collection and initial labelling ran separately. The repository excludes the original rows, trained adapters and per-row predictions.

<details>
<summary>Training and scoring with the private inputs on WSL2</summary>

I used Ubuntu under WSL2, `uv` and an 8 GB NVIDIA GPU. Run these commands from the repository root inside WSL with the source dataset in place.

```bash
bash phase0/setup_env.sh
source ~/.venvs/fitdistill/bin/activate
python train/build_data.py data/2026-12-01/fitdistill-dataset
bash phase0/run.sh train/sweep.py
bash phase0/run.sh train/train_lora.py --run-name final-r32-lr0.0002 --rank 32 --lr 2e-4 --epochs 1.0
```

The [first GPU queue](eval/gpu_queue.sh) uses the rank-32 adapter. The [second queue](eval/gpu_queue_extras.sh) requires additional trained adapters. The [Claude baseline](baselines/claude_api.py) reads `ANTHROPIC_API_KEY` via [phase0/run_api.sh](phase0/run_api.sh) from a local, git-ignored `.env` file.

With the virtual environment active, `make eval` scores existing predictions in `results/preds/` against `data/build/gold.jsonl` and regenerates calibration plots. See the [report](REPORT.md) for run settings and the [project write-up](docs/blog-post.md) for the decisions behind them.

</details>

## Licence

The [MIT licence](LICENSE) covers the code and committed results. The private datasets, reference labels and predictions are excluded.
