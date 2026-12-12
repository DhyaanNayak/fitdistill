# Run from inside the WSL venv:  source ~/.venvs/fitdistill/bin/activate && make test
# From Windows, without activating: wsl -d Ubuntu -- bash /mnt/c/SN/fitdistill/phase0/run.sh -m pytest tests -q
# (run.sh execs python, so make itself needs the venv active; see README "Reproducing").
PY ?= python

.PHONY: eval test errors

# Score every results/preds/*.jsonl against gold (writes results/eval_summary.json, eval_table.md) and redraw the
# reliability plots. Needs data/build/gold.jsonl and results/preds/ (both private, not in git). Does not generate
# predictions: that needs the GPU, see eval/gen_preds.py and eval/gpu_queue.sh.
eval:
	$(PY) eval/run.py
	$(PY) eval/calibration.py

test:
	$(PY) -m pytest tests -q

# Private per-row error dumps (results/preds/errors_<system>.jsonl, git-ignored).
errors:
	$(PY) eval/errors.py
