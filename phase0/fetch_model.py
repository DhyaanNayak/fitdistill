"""Download a new Hub model on CPU at an explicit commit and print the revision to pin.

    fetch_model.py <repo_id> [--revision SHA]    # default: current head of main, resolved once and then pinned

Safetensors + tokenizer/config files only (no pickles, no trust_remote_code). Afterwards run
`phase0/verify_models.py <repo_id>` (sha256 against the Hub LFS records) and add the revision to eval/common.py PINNED_REVISIONS.
"""
import argparse
from huggingface_hub import HfApi, snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("repo_id")
ap.add_argument("--revision", default=None)
args = ap.parse_args()
sha = args.revision or HfApi().model_info(args.repo_id).sha
path = snapshot_download(args.repo_id, revision=sha, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges.txt"])
print(f"repo={args.repo_id} revision={sha}\npath={path}")
