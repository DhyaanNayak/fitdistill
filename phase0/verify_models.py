"""List models in the HF cache and verify each local file's sha256 against the Hub's LFS metadata.

    verify_models.py                 # every cached repo
    verify_models.py Qwen/Qwen3-0.6B # only the listed repo ids; exit 1 if any file is BAD or not on the Hub
"""
import hashlib
import sys
from huggingface_hub import scan_cache_dir, HfApi
api = HfApi()
only = set(sys.argv[1:])
bad_total = 0
for repo in scan_cache_dir().repos:
    if only and repo.repo_id not in only:
        continue
    print(f"== {repo.repo_type} {repo.repo_id}  {repo.size_on_disk/1e9:.2f} GB")
    for rev in repo.revisions:
        info = api.model_info(repo.repo_id, revision=rev.commit_hash, files_metadata=True)
        remote = {s.rfilename: s for s in info.siblings}
        print(f"   revision {rev.commit_hash}  author={info.author}  license={info.card_data.get('license') if info.card_data else None}")
        for f in sorted(rev.files, key=lambda f: f.file_name):
            r = remote.get(f.file_name)
            if r is None:
                print(f"   ?? {f.file_name} not on hub")
                bad_total += 1
                continue
            if r.lfs:
                h = hashlib.sha256()
                with open(f.blob_path, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 24), b""):
                        h.update(chunk)
                ok = h.hexdigest() == r.lfs.sha256
                print(f"   {'OK ' if ok else 'BAD'} sha256 {f.file_name} ({f.size_on_disk/1e9:.2f} GB)")
            else:
                ok = f.size_on_disk == r.size
                print(f"   {'OK ' if ok else 'BAD'} size   {f.file_name}")
            bad_total += not ok
sys.exit(1 if bad_total else 0)
