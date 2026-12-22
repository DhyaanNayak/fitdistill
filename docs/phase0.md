# Phase 0 (laptop): environment and smoke LoRA

Week 0.5 (environment and smoke tests). Measured on 2026-12-01.

## Machine

- NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB (7.93 GB visible to CUDA), sm_120, Windows driver 617.14.
- WSL2 distro `Ubuntu` 26.04, kernel 6.18 (WSL), 16 vCPUs, WSL memory capped at 10 GB by `.wslconfig`
  (global, shared with other distros).
- Free disk: ~990 GB in WSL, ~350 GB on C:.
- Windows apps hold some VRAM while idle (about 1.2 GB seen, e.g. Handy). Close them before training runs.

## Stack (proven, `results/phase0_env.json`)

| Package | Version |
|---|---|
| Python | 3.12.16 (uv) |
| torch | 2.14.1+cu130 (arch list includes sm_120; bf16 matmul OK) |
| transformers | 5.24.1 |
| peft | 0.22.0 |
| trl | 1.19.0 |
| datasets | 5.2.0 |
| accelerate | 1.16.0 |
| bitsandbytes | 0.50.2 |

Unsloth, vLLM and llama.cpp are not installed yet.

## Smoke LoRA: Qwen3-1.7B, bf16 LoRA r16 all-linear, 50 steps, toy data

The toy data is invented, in the real format: chat prompt → compact JSON label, completion-only loss, 30% long
posting items (~1.4k tokens), max_length 2048, gradient checkpointing on.

| Run | batch × accum | train time | train tok/s | peak VRAM | loss first → last |
|---|---|---|---|---|---|
| 1 | 4 × 4 | 777 s | ~370 | not recorded (crash); 7.5 GB total in use on the card | 6.08 → 0.027 |
| 2 | 2 × 8 | 564 s | 513 | 4.19 GB allocated / 4.28 reserved | 6.07 → 0.027 |

Same effective batch (16), same data: batch 2 is 27% faster. Batch 4 most likely spilled into shared system RAM
(WDDM sysmem fallback slows down instead of OOMing), so **keep peak VRAM well under ~6.5 GB** and treat a sudden
slowdown as a memory symptom. The toy rows top out at 1,200 tokens; real postings run 1.5-2k, so recheck peak VRAM
on the real data before the sweep.

Adapter reload + generate (fresh process) worked both times: valid JSON `{"fit":"yes","reason":"role_match"}`,
3.31 GB peak. HF generate with an unmerged adapter decoded at 12.9 and then 1.4 tok/s; that spread is noise,
not a serving number. Latency is measured on the chosen server (vLLM or llama.cpp).

## Models downloaded (verified with `phase0/verify_models.py`)

| Model | Revision | Licence | Check |
|---|---|---|---|
| `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Apache-2.0 | weight shards' sha256 match Hub LFS records; safetensors only; no `trust_remote_code` |

Load with this revision pinned (`--revision`), so later runs cannot pick up a changed upstream commit.

## Findings

- **Reloading in the training process fails on WSL** with `CUDA driver error: device not ready / Failed to create
  GPU mapping`. The smoke script now writes the training metrics first and runs the reload probe in a fresh
  process. Use the same pattern in `train/` and `eval/`: never train and evaluate in one process.
- `wsl.exe` re-parses its command line, so `$VAR` in inline commands is lost. Run scripts (`phase0/run.sh`)
  instead.

## Week-1 data received (2026-12-01) and the training build

Zip `fitdistill-dataset-2026-12-01.zip` (sha256 `9ab48f60…b792`, from week-1 repo commit `daf51f7`): data files only,
no unsafe paths; all 22 files match its `MANIFEST.json`. Extracted to `data/2026-12-01/` (git-ignored).

**My decisions**
- `gold_fable.jsonl` (1,200 rows, labeller field `claude-fable-5-2`) provides the Claude reference labels.

**Fixes made here** (`train/build_data.py`, recorded in `data/build/BUILD.json`, deterministic: a rebuild is
byte-identical)
- The zip's `splits.jsonl` can't be used: its `item_id` isn't derivable from the shipped files (silver rows are keyed
  by `pair_id = sha1("origin|title|target")[:12]`). The split is re-derived here with the plan's rules.
- Leakage groups: title items by normalised title; postings by normalised company. Cross-linking them chained
  everything into one 2,005-item group, so the two kinds remain separate. The initial check counted 126
  non-synthetic postings in train or validation matching a test title before filtering and downsampling.
  See the [final split audit](../data/README.md#title-overlap) for the revised method.
- All gold items' groups → test. Synthetic → train, only `synthetic_kept` rows (16 dropped). Non-gold CRM titles
  split normally (CRM-all-in-test left valid with 4 GTM positives).
- Stratified group split (stratum = the group's rarest label), 80/10/10 by rows.
- One shared prompt/label format (`train/format.py`, `fmt-v1`) for train, eval and serving.

| File | Rows | AI yes | GTM yes | real (non-synthetic) eligibility, non-unknown |
|---|---|---|---|---|
| train | 28,404 | 767 | 208 | not_eligible 1,694, intl 74, remote 56, uk 10 (+600 synthetic uk) |
| valid | 3,372 | 60 | 17 | not_eligible 206, intl 20, remote 10, uk 6 |
| test_silver | 5,212 | 222 | 61 | held-out silver, for a larger secondary test |
| gold | 1,200 | | | the evaluation set (800 Part 1, 400 Part 2) |

**Checks**
- Tokens (Qwen3 template): titles p50 162 / max 219; postings p50 ~800 / p95 ~1,300 / max 1,892. Nothing exceeds
  `max_length=2048`.
- Peak VRAM on the longest real rows, batch 2: 4.39 GB; ~1,150 train tok/s on long rows.
- One epoch is ~12M tokens: roughly 3 h at the measured rates. Packing / padding-free batching or Unsloth are the
  levers if sweeps are too slow.

**Known data limits (for the report)**
- Real `uk_sponsorship` is 26 silver rows from 4 companies, and gold has 5 `uk_sponsorship` and 5
  `intl_sponsor_or_relocation`: report with wide CIs or merge into "eligible" (plan section 9).
- 24 gold title pairs have no silver label (dead-lettered); 10 titles carry U+FFFD from the source encoding.
- The Sonnet audit wasn't run (100-row queue only).

## Training-time reductions (build-v4)

**1. Easy-negative downsampling** (`train/build_data.py`, `BUILD_VERSION = "build-v4"`, train split only).
- Rule: silver `fit == "no"`, `reason == "off_role"`, confidence >= 0.9, and (title item, or posting with eligibility
  `unknown`). Non-synthetic only. Everything else is kept: positives, `reject_family` / `seniority_mismatch`
  (hard negatives), low-confidence rows, postings with non-unknown eligibility, all synthetic rows.
- Keep rate `EASY_NEG_KEEP = 0.25`, chosen by a hash of `SEED | item key | target` (deterministic; rebuild is
  byte-identical, checked by hashing every output twice). Kept rows carry `meta["easy_negative"] = true`; reweight
  by 1/0.25 if a calibrated analysis needs the original prior.
- Counts (`data/build/BUILD.json`, `easy_negative_downsampling`): 16,015 easy negatives seen, 4,018 kept, 11,997
  dropped. Train rows 28,404 -> 16,407. Train JSON chars 66.6M -> 40.2M. Train tokens after: 7,254,133 (measured,
  Qwen3 template, truncated at 2048); before ~12M (`~est`, same ratio as chars, matches the earlier ~12M figure).
- valid, test_silver, gold, items files: sha256 unchanged versus build-v3 (only `train.jsonl` and the version string in
  `data/MANIFEST.json` changed; new train sha256 `cf665041...5eca8`, was `cf0f3365...3b28`).
- Side effect to know: the train prior shifts toward positives and hard negatives (off_role no-rows are now a
  smaller share), so raw probabilities are not calibrated to the original base rate.

**2. Length grouping** (`train/train_lora.py`). transformers 5.24.1 has no `group_by_length`; it is
`train_sampling_strategy="group_by_length"` (`LengthGroupedSampler`: random permutation, megabatches of
`min(len // (16*4), 50) * 16` = 800 rows, sorted by length descending within a megabatch, lengths read from
`input_ids`). Used as is, on by default (`--no-group-by-length` for the random sampler). Consequence: consecutive
optimizer steps are length-homogeneous (title-only steps next to posting-heavy steps), and the first 30 steps see
the longest rows of the first megabatch.

**Measured** (30 steps, batch 2 x accum 8, 480 rows, same seed, 4 evals of 400 rows included in the run but excluded
from train seconds):

| Run | train s | unpadded tokens seen | train tok/s | rows/s | peak VRAM alloc / reserved | eval s (4 evals) |
|---|---|---|---|---|---|---|
| grouped (`smoke-grouped`) | 242.3 | 303,208 | 1,251.6 | 1.98 | 4.38 / 4.67 GB | 283.2 |
| random (`smoke-ungrouped`) | 366.9 | 205,900 | 561.1 | 1.31 | 4.58 / 4.68 GB | 366.5 |

The grouped sample is biased toward long rows (303k tokens in 480 rows vs 206k for random), which flatters tok/s a
little; per row it is still 1.5x faster (0.50 vs 0.76 s/row). Peak VRAM did not increase. Real-data tok/s moves with
the length mix, so treat the estimates below as +-25%.

**Estimates** (7,254,133 train tokens/epoch, 1,025 optimizer steps; per-run extras from the smoke runs: 4 evals ~283 s,
`val_f1` on 600 rows 346 s at 1.73 rows/s, model load + tokenizing ~90 s):

| What | Train | Extras | Total |
|---|---|---|---|
| 1 epoch, grouped (1,252 tok/s) | 96.6 min | ~12 min | ~1.8 h |
| 0.25 epoch (256 steps), grouped | 24.2 min | ~12 min | ~36 min |
| 6-run sweep (3 ranks x 2 lrs), grouped | | | ~3.6 h |
| 1 epoch, random sampler (561 tok/s) | 3.6 h | ~12 min | ~3.8 h (conservative bound) |
| build-v3 data (~12M tokens), random sampler | ~5.9 h `~est` | | |

The evals and `val_f1` are about a third of each sweep run. If the sweep is too slow, cut `--eval-rows` or `--val-rows`
(`train/sweep.py` runs the defaults: 400 and 600).

**3. Scripts.** `train/train_lora.py` (one run, writes `results/train_<run>.json`), `train/val_f1.py` (fresh-process
generative scoring, merges `"val"`), `train/sweep.py` + `train/configs/sweep.json` (6 runs, resumable, writes
`results/sweep_summary.json`). The 30-step smoke runs after 30 steps give near-zero F1 (AI-fit F1 0.03 on 600 rows,
invalid-output rate 0.0): that only proves the plumbing.

**Overnight restart log (2026-12-03).** 02:46 sweep stopped by the Claude Code low-memory guard during run 3's val_f1 model load (Windows available ~0.5 GB). Cause: the WSL VM held ~6.3 GB of freed Linux memory that was not returned to Windows. Fix: `drop_caches=3` + `compact_memory` as root returned it (vmmemWSL 6.3 -> 1.1 GB, Windows available 7.3 GB). Restart 1 of 2 at 02:48; runs 1-3 kept (resumable).

04:35 full-epoch run final-r32-lr0.0002 stopped at startup by the low-memory guard (Windows compressed memory ~4.5 GB, available 2.8 GB after reclaim). Restart 1 of 2 for this job at 04:45 with 7.6 GB available.

06:30 GPU queue (eval/gpu_queue.sh) stopped by the low-memory guard while loading Qwen3-1.7B for the first step (final LoRA gold predictions); nothing written. Windows available 3.5 GB after reclaim (< 6 GB rule): waiting. Pattern: stops happen at model-load spikes.
06:45 GPU queue restart 1 of 2 (Windows available 7.1 GB after reclaim).

07:19-08:13 four gen_preds steps (1.7B LoRA-final, 1.7B zero/5-shot, 0.6B 5-shot) failed with 'CUDA driver error: device not ready / Failed to create GPU mapping' (WSL); 0.6B zero-shot and ModernBERT succeeded. 08:15 retry via a retry queue (since merged into eval/gpu_queue.sh): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False, --batch 4.
08:14 retry queue stopped at startup by the low-memory guard; restart 1 of 2 at 08:16 with 7.2 GB available.
09:33 final generation queue (since merged into eval/gpu_queue.sh) stopped at startup by the low-memory guard; restart 1 of 2 at 09:43 with 6.9 GB available.
10:17 final generation queue stopped by the low-memory guard during qwen3-1.7b-5shot (LoRA-final and 1.7B zero-shot already done); restart 2 of 2 at 10:18 with 7.5 GB available.
