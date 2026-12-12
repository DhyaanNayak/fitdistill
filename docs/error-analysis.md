# Error analysis: ModernBERT and Qwen3-1.7B LoRA on gold

**Claude read the error rows for me; I have not re-read them yet.** Claude read every error row in the dump (title, location, the first 400 to 1,500 characters of the description where there is one, gold label and evidence, prediction). It read two descriptions in full (rows 435 and 388) and skimmed the rest of the text, so "gold looks wrong" below is a judgment from partial reading, not a verified relabel. The gold labels themselves come from `claude-fable-5-2` (see `REPORT.md`).

Privacy: this file has no descriptions, evidence quotes or titles from the crm, reed, kaggle or remote origins. Examples are described in the abstract. The row dumps are `results/preds/errors_<system>.jsonl` (git-ignored), made by `eval/errors.py`. Row numbers `#n` are the 0-based gold row index (`i`).

## What was read

| | ModernBERT | Qwen3-1.7B LoRA (r32, lr 2e-4) |
|---|---|---|
| Fit errors (1,200 rows, both targets) | 35 (16 false positives, 19 false negatives) | 41 (14 FP, 27 FN) |
| Eligibility errors (200 scored rows) | 18 | 10 |
| Error rows in the dump | 53 | 50 (one row has both kinds) |
| By origin | crm 25, kaggle 12, remote 12, reed 4 | crm 32, remote 10, kaggle 7, reed 1 |

All 103 dumped rows were read, so the 30-per-model minimum is met. Fit errors shared by both models: 25 rows (51 distinct rows fail on at least one model). Eligibility errors shared: 6 rows (22 distinct).

## Fit errors: classes

Each row is assigned to one class (a row exists per target, so the same title can appear twice with different gold). Counts are rows; shared means both models are wrong on that row.

| Class | Rows | ModernBERT | LoRA | Shared |
|---|---|---|---|---|
| FN: GTM-family wording (forward-deployed, solutions, applied-AI or founding-GTM titles for the GTM target, gold yes) | 12 | 5 | 11 | 4 |
| FN: AI role with unconventional wording (agents, domain-prefixed "AI x Engineer", full-stack with AI, tooling, architect; AI target, gold yes) | 11 | 9 | 8 | 6 |
| FN: DevOps / MLOps / platform titles predicted `reject_family` although gold is yes | 5 | 5 | 5 | 5 |
| FN: founder / founding-engineer titles (gold yes, `accept_family`) | 3 | 0 | 3 | 0 |
| FP: freelance "AI trainer" annotation gigs predicted yes (gold `off_role`) | 9 | 7 | 9 | 7 |
| FP: AI or GTM keyword in a title for a different role (consultant, strategy lead, React developer, robotics, systems engineering, sales engineer, solutions architect, growth) | 9 | 8 | 3 | 2 |
| FP: level mismatch (research fellowship, AVP) predicted yes | 2 | 1 | 2 | 1 |
| **Total** | **51** | **35** | **41** | **25** |

What the classes say:

- **The DevOps/MLOps class is the one clean systematic error.** All five rows fail on both models. Both predict `reject_family` for any title that leads with DevOps or MLOps, while gold treats the AI-qualified ones as yes. Two caveats: the training silver labels may teach that rule, and one of the five (a junior DevOps/MLOps title) may be a gold mistake (see below).
- **The AI-trainer gigs are the largest shared false-positive group.** The titles are a coding-specialist label plus "AI trainer" and a spoken-language suffix: the title carries AI plus a coding word, the job is annotation work. 7 of 9 rows are shared, and the LoRA model gets all 9 wrong. These are not gold mistakes: gold says `off_role` and the descriptions describe annotation work. All 9 are from the remote origin, so they are one repeated pattern, not nine independent failures.
- **LoRA misses GTM positives more than ModernBERT** (11 of 12 against 5 of 12). That is the recall gap already in `REPORT.md` (0.714 against 0.881), and it comes from the title wording class, not from random noise.
- **ModernBERT is the more trigger-happy on keywords** (8 of 9 against 3 of 9 on the FP keyword class).
- No error falls on the non-English slice (see below).

## Eligibility errors: classes

| Class | Rows | ModernBERT | LoRA | Shared |
|---|---|---|---|---|
| Explicit "no sponsorship" or residency restriction missed (gold `not_eligible`, predicted `unknown`) | 9 | 9 | 3 | 3 |
| Negated sponsorship read as an offer (gold `not_eligible`, predicted `intl_sponsor_or_relocation`) | 1 | 1 | 0 | 0 |
| Sponsorship offer missed or put in the wrong eligible class (gold `uk_sponsorship` or `intl_sponsor_or_relocation`) | 6 | 4 | 5 | 3 |
| `not_eligible` predicted where gold is `unknown` | 4 | 3 | 1 | 0 |
| `remote_global` missed (predicted `unknown`) | 2 | 1 | 1 | 0 |
| **Total** | **22** | **18** | **10** | **6** |

- **ModernBERT's weakness is the first class**: it fails 9 of 9 explicit "not eligible" cues where the LoRA model fails 3. This matches the not_eligible recall in the report (0.878 against 0.963). In most of these rows the cue is one short sentence inside a long posting. Hypothesis, not tested: mean pooling over a long input dilutes it.
- **Sponsorship offers are hard for both** (3 shared rows). Several are the same company template (a conditional sponsorship sentence), so the 6 rows are fewer independent cases than they look. One LoRA error is a `uk_sponsorship` against `intl_sponsor_or_relocation` confusion on a London posting; those two classes have 5 gold rows each.
- **The LoRA model errs the other way less often**: 1 over-predicted `not_eligible` against 3.
- Row #410 fails on both fit and eligibility for the LoRA model.

## Gold-label doubts

Of the 72 distinct error rows (51 fit + 22 eligibility, minus the one row in both), **4 look like gold-label mistakes or inconsistencies to Claude**, about 6%. This is a lower bound on what a careful human would find, because most descriptions were only skimmed.

| Row | Why it looks wrong |
|---|---|
| #435 (GTM target, remote origin) | A solution sales engineer role, gold `off_role`. A similar solutions-engineer title elsewhere in gold is yes for GTM. ModernBERT predicts yes. |
| #597 (GTM target, crm) | A founding product engineer title gold-labelled yes for GTM. |
| #626 (AI target, crm) | A junior DevOps/MLOps title gold-labelled yes, while the other DevOps-led titles are the class both models reject. Both models predict no. |
| #795 (GTM target, crm) | A technical co-founder title gold-labelled yes for GTM, with the same title also yes for AI (#794). LoRA predicts no. |

The other direction is also worth a note: rows #388 and #386 look like model errors, but they show a conflict inside the input. For #388 the structured location says US-only while the description says anyone in the world can apply, and gold follows the description. For #386 the location lists a set of European countries including the UK and gold says `unknown`; a stricter rubric could call it `uk_sponsorship` or `not_eligible`. Both were counted as model errors, not gold mistakes.

So almost all of the 72 rows (68 by this reading) are model mistakes or genuinely ambiguous input, and the gold label noise does not explain the gap between the models.

## Caveats

- Counts are on one gold set: 1,200 fit rows, 200 eligibility rows, 42 GTM positives. Class counts of 2 or 3 rows are anecdotes.
- Class assignment is a single label per row chosen by Claude. Several rows fit two classes (a founding title that is also GTM wording); the more specific class was used.
- Rows come in per-target pairs sharing a title and, for postings, the same text, so the effective number of independent cases is lower than the row counts.
- The remote-origin AI-trainer gigs inflate the FP counts: they are 16 of the 30 false positives (7 ModernBERT + 9 LoRA) across the two models.

## Non-English slice

`eval/lang.py` tags titles as non-English by script, diacritics, gender markers (m/w/d, h/f) and a short stop-word list. Gold has **70 rows tagged** (35 titles, each for both targets; all are title rows, so no eligibility rows) with **1 positive** (AI target). 64 of the 70 are origin=public, 6 are crm. The slice is far too small for any comparison: GTM has zero positives and AI has one. Both models and TF-IDF get that one positive right and neither model makes an error on any of the 70 rows, so the only usable statement is "no false positives on 69 non-English negatives", which says the models do not fire on non-English titles, not that they understand them. The word list was tuned by reading gold titles, so recall on other data will be lower.
