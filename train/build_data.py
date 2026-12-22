"""Build the frozen training/eval files from the week-1 dataset zip.

    python train/build_data.py data/2026-12-01/fitdistill-dataset            # writes data/build/

Why this exists: the zip's splits.jsonl is keyed by an item_id that the week-1 code derives from hidden state, so it
can't be joined to the silver labels here. This script re-derives the split on the laptop with the plan's rules
(section 3) and records every decision in data/build/BUILD.json:

- Leakage groups: title items group by normalised title (the title IS the Part 1 input); posting items group by
  normalised company (near-duplicate descriptions). Linking both ways chained unrelated jobs through common titles and
  big employers into one 2,005-item group (build-v1), so the two kinds don't cross-link. The final audit counts reference rows
  whose normalised title appears in retained training data, across both kinds and targets.
  Synthetic items never link (always train, by design).
- Every gold item's group goes to test. Non-gold CRM titles split like everything else: the 182 gold CRM titles are
  the in-distribution test slice, and CRM is the richest source of real positives for training. Synthetic items go
  to train, and only those in synthetic_kept.jsonl (the eligibility consistency filter).
- Other groups: stratified by the group's rarest label, then 80/10/10 by rows in hash order.
- Postings whose silver eligibility differs between the two targets are dropped from train/valid (label noise),
  and counted.
- Easy-negative downsampling (build-v4, TRAIN only, to cut training time): a silver row with fit "no", reason
  "off_role", silver confidence >= 0.9 and (a title item, or a posting whose eligibility is "unknown") keeps only a
  deterministic EASY_NEG_KEEP share, chosen by a hash of SEED + item key + target. Everything else is kept: all
  positives, reject_family / seniority_mismatch (hard negatives), low-confidence rows, postings with real
  eligibility, synthetic rows. valid, test_silver and gold are untouched. Kept easy negatives carry
  meta["easy_negative"] = true so analysis can reweight (inverse of the keep rate).

Outputs (all git-ignored except data/MANIFEST.json, which holds only names, counts and hashes):
  train.jsonl / valid.jsonl   {"prompt": [...], "completion": [...], "meta": {...}}   chat format for TRL
  test_silver.jsonl           same format, silver labels, held-out groups (not gold)
  gold.jsonl                  {"prompt": [...], "gold": {...}, "meta": {...}}          the evaluation set
  items.jsonl                 one row per item with its split and group, for audits
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.common import TARGETS, prompt_fields  # noqa: E402
from train.format import FORMAT_VERSION, label_json, prompt_messages  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BUILD_VERSION = "build-v4"
SEED = "fitdistill-13"
EASY_NEG_KEEP = 0.25
EASY_NEG_RULE = 'fit == "no" and reason == "off_role" and silver confidence >= 0.9 and (title item or posting eligibility "unknown"); train only, non-synthetic'
RATIOS = (("train", 0.80), ("valid", 0.10), ("test", 0.10))
COMPANY_SUFFIX = re.compile(r"\b(inc|llc|ltd|limited|plc|corp|corporation|co|gmbh|company|group)\b\.?")


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def title_overlap(train, gold):
    """Count reference rows matching a retained training title. Keep row indices private."""
    seen = collections.defaultdict(set)
    for row in train:
        seen[norm_title(prompt_fields(row)["title"])].add(row["meta"]["target"])
    counts = {t: {"rows": 0, "seen_same_target": 0, "seen_other_target_only": 0, "unseen": 0} for t in TARGETS}
    unseen = []
    for i, row in enumerate(gold):
        target = row["meta"]["target"]
        targets = seen.get(norm_title(prompt_fields(row)["title"]))
        bucket = counts[target]
        bucket["rows"] += 1
        if not targets:
            bucket["unseen"] += 1
            unseen.append(i)
        elif target in targets:
            bucket["seen_same_target"] += 1
        else:
            bucket["seen_other_target_only"] += 1
    return counts, unseen


def norm_title(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"\s+", " ", s).strip()


def norm_company(s: str | None) -> str | None:
    if not s:
        return None
    s = unicodedata.normalize("NFKC", s).casefold()
    s = COMPANY_SUFFIX.sub("", re.sub(r"[^\w\s]", " ", s))
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def sha1_12(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


class DSU:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def load_postings(d: Path) -> dict[tuple[str, str], dict]:
    """(origin, job_key) -> {title, company, location, description}."""
    out: dict[tuple[str, str], dict] = {}
    for name, origin in (("kaggle_postings", "kaggle"), ("remote_postings", "remote"), ("synthetic_postings", "synthetic")):
        for r in rows(d / f"sources/{name}.jsonl"):
            out[(origin, str(r["job_id"]))] = {k: r.get(k) for k in ("title", "company", "location", "description")} | {
                "intended_eligibility": r.get("intended_eligibility")
            }
    for name in ("reed_details", "reed_sponsor_details"):
        for r in rows(d / f"sources/{name}.jsonl"):
            out[("reed", str(r["jobId"]))] = {
                "title": r.get("jobTitle"),
                "company": r.get("employerName"),
                "location": r.get("locationName"),
                "description": r.get("description"),
            }
    return out


def item_key(r: dict) -> tuple[str, str, str]:
    """Silver/gold row -> item key. Title items: (title, origin, title). Postings: (desc, origin, job_key)."""
    if r["kind"] == "desc":
        return ("desc", r["origin"], str(r["job_key"]))
    return ("title", r["origin"], r["title"])


def is_easy_negative(s: dict, kind: str) -> bool:
    return s["fit"] == "no" and s["reason"] == "off_role" and s["confidence"] >= 0.9 and (kind == "title" or s["eligibility"] == "unknown")


def keep_easy_negative(key: tuple, target: str) -> bool:
    h = int(hashlib.sha256(f"{SEED}|easyneg|{'|'.join(key)}|{target}".encode()).hexdigest()[:8], 16)
    return h / 2**32 < EASY_NEG_KEEP


def stratum(its: list[dict]) -> str:
    """A group's rarest silver label, for the stratified split."""
    fits = {(t, r["fit"]) for it in its for t, r in it["silver"].items()}
    eligs = {r["eligibility"] for it in its for r in it["silver"].values()}
    if ("GTM Engineer", "yes") in fits:
        return "gtm_yes"
    for e in ("uk_sponsorship", "intl_sponsor_or_relocation", "remote_global"):
        if e in eligs:
            return e
    if ("AI Engineer", "yes") in fits:
        return "ai_yes"
    if "not_eligible" in eligs:
        return "not_eligible"
    return "other"


def main(dataset_dir: str) -> None:
    d = Path(dataset_dir)
    out_dir = REPO / "data" / "build"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_in = (d / "MANIFEST.json").read_bytes()

    silver = rows(d / "labels/silver.jsonl")
    gold = rows(d / "labels/gold_fable.jsonl")
    queue = {(q["item_id"], q["target"]): q for q in rows(d / "labels/gold_queue.jsonl")}
    kept_synth = {r["job_id"] for r in rows(d / "labels/synthetic_kept.jsonl")}
    postings = load_postings(d)
    silver_by_id = {r["id"]: r for r in silver}
    stats: collections.Counter = collections.Counter()

    # ---- items -------------------------------------------------------------------------------------------------
    items: dict[tuple, dict] = {}
    for r in silver:
        k = item_key(r)
        it = items.setdefault(k, {"kind": k[0], "origin": k[1], "title": r["title"], "silver": {}, "gold": {}})
        it["silver"][r["target"]] = r
        if k[0] == "desc":
            it["job_key"] = str(r["job_key"])

    # Resolve each gold row to an item: via pair_id -> silver row; else (title items) via pair_id's definition
    # sha1("origin|title|target"); else (postings) via a unique title in the source.
    unresolved = []
    for g in gold:
        q = queue[(g["item_id"], g["target"])]
        s = silver_by_id.get(q["pair_id"])
        if s is not None:
            k = item_key(s)
        elif q["part"] == 1:
            k = ("title", q["origin"], q["title"])
            items.setdefault(k, {"kind": "title", "origin": q["origin"], "title": q["title"], "silver": {}, "gold": {}})
            stats["gold_title_items_without_silver"] += 1
        else:
            cands = [jk for (o, jk), p in postings.items() if o == q["origin"] and p["title"] == q["title"]]
            if len(cands) != 1:
                unresolved.append({"item_id": g["item_id"], "target": g["target"], "candidates": len(cands)})
                continue
            k = ("desc", q["origin"], cands[0])
            items.setdefault(k, {"kind": "desc", "origin": q["origin"], "title": q["title"], "job_key": cands[0], "silver": {}, "gold": {}})
            stats["gold_postings_resolved_by_unique_title"] += 1
        items[k]["gold"][g["target"]] = g | {"part": q["part"]}

    # ---- leakage groups ----------------------------------------------------------------------------------------
    dsu = DSU()
    for k, it in items.items():
        node = "item:" + "|".join(k)
        dsu.find(node)
        if it["origin"] == "synthetic":
            continue
        if it["kind"] == "title":
            dsu.union(node, "t:" + norm_title(it["title"]))
        else:
            p = postings.get((it["origin"], it["job_key"]))
            if p and (c := norm_company(p.get("company"))):
                dsu.union(node, "c:" + c)

    groups: dict[str, list[tuple]] = collections.defaultdict(list)
    for k in items:
        groups[dsu.find("item:" + "|".join(k))].append(k)

    # ---- split -------------------------------------------------------------------------------------------------
    split_of_group: dict[str, str] = {}
    strata: dict[str, list[str]] = collections.defaultdict(list)
    for gid, keys in groups.items():
        its = [items[k] for k in keys]
        if any(it["gold"] for it in its):
            split_of_group[gid] = "test"
        elif all(it["origin"] == "synthetic" for it in its):
            split_of_group[gid] = "train"
        else:
            strata[stratum(its)].append(gid)
    # Stratified group split: within each stratum (the group's rarest label), walk groups in hash order and fill
    # 80/10/10 by row count, so rare labels (GTM yes, real UK sponsorship) reach valid and test too.
    for name, gids in sorted(strata.items()):
        gids.sort(key=lambda g: hashlib.sha256(f"{SEED}|{min(groups[g])}".encode()).hexdigest())
        total = sum(len(groups[g]) for g in gids)
        filled = collections.Counter()
        for g in gids:
            # the split furthest below its target share takes the next group
            split = min(RATIOS, key=lambda r: filled[r[0]] / total - r[1])[0]
            split_of_group[g] = split
            filled[split] += len(groups[g])
        stats[f"stratum_groups_{name}"] = len(gids)

    # ---- write -------------------------------------------------------------------------------------------------
    files = {n: (out_dir / f"{n}.jsonl").open("w", encoding="utf-8", newline="\n") for n in ("train", "valid", "test_silver", "gold", "items")}
    sizes = collections.Counter()
    train_chars = collections.Counter()
    try:
        for k, it in sorted(items.items()):
            gid = dsu.find("item:" + "|".join(k))
            split = split_of_group[gid]
            posting = postings.get((it["origin"], it.get("job_key"))) if it["kind"] == "desc" else None
            if it["kind"] == "desc" and posting is None:
                stats["desc_items_missing_source"] += 1
                continue
            loc = posting["location"] if posting else None
            desc = posting["description"] if posting else None
            files["items"].write(json.dumps({"kind": it["kind"], "origin": it["origin"], "title": it["title"], "job_key": it.get("job_key"),
                                             "split": split, "group": sha1_12(gid), "gold": sorted(it["gold"])}, ensure_ascii=False) + "\n")
            meta_base = {"origin": it["origin"], "kind": it["kind"], "group": sha1_12(gid), "synthetic": it["origin"] == "synthetic"}

            for target, g in sorted(it["gold"].items()):
                elig = g["eligibility"] if it["kind"] == "desc" else None
                files["gold"].write(json.dumps({
                    "prompt": prompt_messages(target, it["title"], loc, desc),
                    "gold": {"fit": g["fit"], "reason": g["reason"], "eligibility": elig, "evidence": g.get("evidence")},
                    "meta": meta_base | {"target": target, "part": g["part"], "gold_confidence": g["confidence"]},
                }, ensure_ascii=False) + "\n")
                sizes["gold"] += 1

            if it["origin"] == "synthetic" and it.get("job_key") not in kept_synth:
                stats["synthetic_dropped_not_kept"] += 1
                continue
            eligs = {s["eligibility"] for s in it["silver"].values()}
            conflict = it["kind"] == "desc" and len(eligs) > 1
            if conflict:
                stats["postings_eligibility_conflict"] += 1
            out_name = "test_silver" if split == "test" else split
            if conflict and out_name != "test_silver":
                stats["postings_dropped_from_train_valid_for_conflict"] += 1
                continue
            for target, s in sorted(it["silver"].items()):
                elig = s["eligibility"] if it["kind"] == "desc" else None
                meta = meta_base | {"target": target, "silver_confidence": s["confidence"], "eligibility_conflict": conflict}
                line = json.dumps({
                    "prompt": prompt_messages(target, it["title"], loc, desc),
                    "completion": [{"role": "assistant", "content": label_json(s["fit"], s["reason"], elig, s.get("evidence") if elig not in (None, "unknown") else "")}],
                    "meta": meta,
                }, ensure_ascii=False)
                if out_name == "train":
                    easy = it["origin"] != "synthetic" and is_easy_negative(s, it["kind"])
                    train_chars["before"] += len(line)
                    sizes["train_before_downsampling"] += 1
                    if easy:
                        stats["easy_negatives_seen"] += 1
                        if not keep_easy_negative(k, target):
                            stats["easy_negatives_dropped"] += 1
                            continue
                        stats["easy_negatives_kept"] += 1
                        line = json.dumps({**json.loads(line), "meta": meta | {"easy_negative": True}}, ensure_ascii=False)
                    train_chars["after"] += len(line)
                files[out_name].write(line + "\n")
                sizes[out_name] += 1
    finally:
        for f in files.values():
            f.close()

    # ---- report ------------------------------------------------------------------------------------------------
    split_items = collections.Counter((split_of_group[dsu.find("item:" + "|".join(k))], k[1]) for k in items)
    overlap, _ = title_overlap(rows(out_dir / "train.jsonl"), rows(out_dir / "gold.jsonl"))
    gsizes = sorted((len(v) for v in groups.values()), reverse=True)
    hashes = {p.name: {"rows": sum(1 for _ in p.open(encoding="utf-8")), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
              for p in sorted(out_dir.glob("*.jsonl"))}
    build = {
        "build_version": BUILD_VERSION,
        "format_version": FORMAT_VERSION,
        "seed": SEED,
        "ratios": dict(RATIOS),
        "input_manifest_sha256": hashlib.sha256(manifest_in).hexdigest(),
        "input_repo_commit": (d / "meta/repo_commit.txt").read_text().strip(),
        "reference_labeller": "claude-fable-5-2",
        "title_overlap": overlap,
        "rows_written": dict(sizes),
        "items_by_split_origin": {f"{s}/{o}": n for (s, o), n in sorted(split_items.items())},
        "groups": {"count": len(gsizes), "largest": gsizes[:5]},
        "easy_negative_downsampling": {
            "rule": EASY_NEG_RULE,
            "keep_rate": EASY_NEG_KEEP,
            "easy_negatives_seen": stats["easy_negatives_seen"],
            "easy_negatives_kept": stats["easy_negatives_kept"],
            "easy_negatives_dropped": stats["easy_negatives_dropped"],
            "train_rows_before": sizes["train_before_downsampling"],
            "train_rows_after": sizes["train"],
            "train_json_chars_before": train_chars["before"],
            "train_json_chars_after": train_chars["after"],
        },
        "stats": dict(stats),
        "gold_unresolved": unresolved,
        "files": hashes,
    }
    (out_dir / "BUILD.json").write_text(json.dumps(build, indent=2) + "\n", encoding="utf-8")
    (REPO / "data" / "MANIFEST.json").write_text(json.dumps({"input": {"manifest_sha256": build["input_manifest_sha256"], "repo_commit": build["input_repo_commit"]},
                                                             "build_version": BUILD_VERSION, "format_version": FORMAT_VERSION, "files": hashes,
                                                             "reference_labeller": build["reference_labeller"], "title_overlap": overlap}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: build[k] for k in ("rows_written", "easy_negative_downsampling", "items_by_split_origin", "groups", "stats", "gold_unresolved")}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(REPO / "data/2026-12-01/fitdistill-dataset"))
