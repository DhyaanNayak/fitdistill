# data/

Everything in this folder is git-ignored except this README and `MANIFEST.json`. No data is shipped with this repository,
and the code licence (MIT) does not grant any rights to it.

The dataset (`train.jsonl`, `valid.jsonl`, `test.jsonl`, gold labels) is private. It was built from three kinds of source:
a public Kaggle LinkedIn job-postings dataset (CC BY-SA 4.0; titles and labels only, raw descriptions are not published),
job titles collected from Reed, and titles recorded by my own job-search tool. Reed data and the job-search tool's records
are not published. Raw descriptions are not published for any source, and neither are the per-row predictions, which
quote them.

`MANIFEST.json` records file names, row counts and hashes of the frozen dataset, so a run can check it is using the
same files. Build the training files with `train/build_data.py` once you have a dataset in the same format.
