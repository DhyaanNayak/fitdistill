# data/

Everything in this folder is git-ignored except this README and `MANIFEST.json`. No data is shipped with this repository,
and the code licence (MIT) does not grant any rights to it.

The dataset (`train.jsonl`, `valid.jsonl`, `test_silver.jsonl`, `gold.jsonl`) is private. It was built from three kinds of source:
a public Kaggle LinkedIn job-postings dataset (CC BY-SA 4.0; titles and labels only, raw descriptions are not published),
job titles collected from Reed, and titles recorded by my own job-search tool. Reed data and the job-search tool's records
are not published. Raw descriptions are not published for any source, and neither are the per-row predictions, which
quote them.

`MANIFEST.json` records file names, row counts and hashes of the frozen dataset, so a run can check it is using the
same files. Build the training files with `train/build_data.py` once you have a dataset in the same format.

## Title overlap

With the private build files in place, run the following from the repository root.

```bash
python -m eval.title_overlap
python -m eval.title_overlap tfidf_lr modernbert qwen3-1.7b-lora-final-r32-lr0.0002
```

The first command compares each reference row in `gold.jsonl` with the final `train.jsonl` after filtering and downsampling.
It excludes validation. Titles are normalised using Unicode NFKC, case folding and whitespace collapse.
For each role, counts distinguish titles seen under the same role, seen only under another role, and unseen under either role.
The check includes both title records and full postings, including retained synthetic examples.
Future builds include these aggregate counts in `MANIFEST.json`. The original public manifest lacks the counts.

The second command also needs the named prediction files. It reports role-fit F1 on all reference rows and on
rows whose titles never appeared in training for either role. A target with no positives gets a null score.
The subsets can have different class mixes, so score changes alone cannot establish how much memorisation occurred.
Neither command prints titles, descriptions or row identifiers.
