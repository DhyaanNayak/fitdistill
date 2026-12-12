"""Systems 6/7: Claude zero-shot on gold (format.SYSTEM as cached system prompt, user content from the gold prompt).

    wsl -d Ubuntu -- bash /mnt/c/SN/fitdistill/phase0/run_api.sh baselines/claude_api.py --model haiku --prices-confirmed
    python baselines/claude_api.py --model sonnet --dry-run        # no API call: prompt counts + worst-case/expected cost

Reads ONLY env ANTHROPIC_API_KEY (missing -> message, exit 2). Hard spend cap --max-usd per model: every request reserves its
worst case (estimated input + max_tokens output) before it is sent and is not sent if that would pass the cap; actual cost is
computed from response.usage with baselines/claude_prices.json. Resumable: completed rows are appended to
results/preds/claude-<model>.partial (parsed pred + cost, no raw text) and skipped on rerun; the final .jsonl/.meta.json are
written only when all rows are done. Exit 3 if the cap stops the run early. Output is strict-parsed like every other system
(fences or prose around the JSON = invalid). No temperature is sent (newer models may reject it), so runs are not bit-reproducible.
Note: format.SYSTEM is ~150 tokens, below the minimum cacheable prefix, so cache_control is set but likely never hits; cost
is computed from usage either way.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import PREDS_DIR, is_posting, load_gold, read_jsonl, write_preds  # noqa: E402
from train.format import SYSTEM, parse_label  # noqa: E402

MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
# Both models think by default (adaptive). This baseline is a plain zero-shot label call, so thinking is off:
# Haiku 5.5 accepts {"type": "disabled"} at its default effort (medium); Sonnet 5.5 rejects "disabled" and turns
# thinking off with {"type": "between_tools"} (effort high or below; default high).
THINKING = {"claude-haiku-5-5": {"type": "disabled"}, "claude-sonnet-5-5": {"type": "between_tools"}}
PRICES_PATH = Path(__file__).with_name("claude_prices.json")
MAX_TOKENS = 512
RUBRIC_PATH = REPO / "data" / "2026-12-01" / "fitdistill-dataset" / "rubric.md"  # private, git-ignored


def label_schema(posting: bool) -> dict:
    """JSON schema for structured outputs (constrained decoding), mirroring train.format.parse_label."""
    from train.format import ELIGIBILITY, FIT, REASONS

    props: dict = {"fit": {"type": "string", "enum": list(FIT)}, "reason": {"type": "string", "enum": list(REASONS)}}
    if posting:
        props |= {"eligibility": {"type": "string", "enum": list(ELIGIBILITY)}, "evidence": {"type": "string"}}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
TIMEOUT_S = 60.0
SDK_RETRIES = 5  # SDK retries 429/5xx/connection errors with exponential backoff + jitter
CHARS_PER_TOKEN = 3.0  # conservative (real text ~4); used for reservation and dry-run estimates


def est_in_tokens(chars: int) -> int:
    return int(chars / CHARS_PER_TOKEN) + 1


def usd(price: dict, inp: int, out: int, cache_write: int = 0, cache_read: int = 0) -> float:
    return (inp * price["input"] + out * price["output"] + cache_write * price["cache_write"] + cache_read * price["cache_read"]) / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--max-usd", type=float, default=2.5)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only the first N gold rows (smoke); final files are written only for a full run")
    ap.add_argument("--prices-confirmed", action="store_true", help="required for a real run: you checked claude_prices.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--free", action="store_true", help="free generation (no structured outputs); default is JSON-schema constrained")
    ap.add_argument("--rubric", action="store_true", help="append my fit rubric to the system prompt (system name claude-<model>-rubric)")
    args = ap.parse_args()
    model = MODELS[args.model]
    prices = json.loads(PRICES_PATH.read_text())
    price = prices["per_mtok"][model]
    gold = load_gold()
    system_text = SYSTEM
    rubric_sha256 = None
    if args.rubric:
        rubric_bytes = RUBRIC_PATH.read_bytes()
        rubric_sha256 = hashlib.sha256(rubric_bytes).hexdigest()
        system_text = SYSTEM + "\n\n" + rubric_bytes.decode("utf-8")
    system_chars = len(system_text)
    rows = list(range(len(gold) if args.limit is None else args.limit))
    in_est = [est_in_tokens(system_chars + len(gold[i]["prompt"][-1]["content"])) for i in rows]

    if args.dry_run:
        worst = sum(usd(price, t, MAX_TOKENS) for t in in_est)
        expected = sum(usd(price, t, 40 if not is_posting(gold[i]) else 90) for t, i in zip(in_est, rows))
        print(json.dumps({"model": model, "rows": len(rows), "est_input_tokens_total": sum(in_est), "est_input_tokens_p50": int(np.median(in_est)),
                          "worst_case_usd": round(worst, 3), "expected_usd": round(expected, 3), "max_usd": args.max_usd,
                          "prices_verified": prices["verified"] or args.prices_confirmed,
                          "worst_case_exceeds_cap": worst > args.max_usd}))
        return
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        print("ANTHROPIC_API_KEY is not set. Run via phase0/run_api.sh (exports it from the git-ignored .env) or export it.", file=sys.stderr)
        sys.exit(2)
    if not args.prices_confirmed:
        print("Refusing to spend: pass --prices-confirmed after checking baselines/claude_prices.json against current list prices.", file=sys.stderr)
        sys.exit(2)

    import anthropic

    client = anthropic.Anthropic(api_key=key, timeout=TIMEOUT_S, max_retries=SDK_RETRIES)
    sysname = f"claude-{args.model}" + ("-rubric" if args.rubric else "") + ("-free" if args.free else "")
    partial = PREDS_DIR / f"{sysname}.partial"
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    done = {r["i"]: r for r in (read_jsonl(partial) if partial.exists() else [])}
    spent = sum(r["cost_usd"] for r in done.values())
    reserved = 0.0
    lock = threading.Lock()
    stopped = threading.Event()
    system_blocks = [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}]

    def work(i: int, tokens_in: int) -> None:
        nonlocal spent, reserved
        worst = usd(price, tokens_in, MAX_TOKENS)
        with lock:
            if stopped.is_set() or spent + reserved + worst > args.max_usd:
                stopped.set()
                return
            reserved += worst
        try:
            t = time.perf_counter()
            extra = {} if args.free else {"output_config": {"format": {"type": "json_schema", "schema": label_schema(is_posting(gold[i]))}}}
            msg = client.messages.create(model=model, max_tokens=MAX_TOKENS, system=system_blocks, thinking=THINKING[model], **extra,
                                         messages=[{"role": "user", "content": gold[i]["prompt"][-1]["content"]}])
            ms = (time.perf_counter() - t) * 1000
            u = msg.usage
            cost = usd(price, u.input_tokens, u.output_tokens, u.cache_creation_input_tokens or 0, u.cache_read_input_tokens or 0)
            text = "".join(b.text for b in msg.content if b.type == "text")
            rec = {"i": i, "pred": parse_label(text, is_posting(gold[i])), "latency_ms": ms, "cost_usd": cost, "in": u.input_tokens, "out": u.output_tokens,
                   "cache_write": u.cache_creation_input_tokens or 0, "cache_read": u.cache_read_input_tokens or 0, "stop_reason": msg.stop_reason}
        finally:
            with lock:
                reserved -= worst
        with lock:
            spent += cost
            done[i] = rec
            with partial.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

    todo = [(i, t) for i, t in zip(rows, in_est) if i not in done]
    print(f"{model}: {len(done)} done, {len(todo)} to go, spent ${spent:.4f} of ${args.max_usd}", flush=True)
    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(lambda a: work(*a), todo))  # propagates the first unexpected error, after in-flight calls finish
    print(f"spent ${spent:.4f}; done {len(done)}/{len(rows)}")
    if len(done) < len(rows):
        print("stopped early by the spend cap; rerun with a higher --max-usd to resume", file=sys.stderr)
        sys.exit(3)
    if args.limit is not None:
        print("--limit run: final prediction files not written")
        return
    recs = [done[i] for i in rows]
    lat = [r["latency_ms"] for r in recs]
    write_preds(sysname, [{"i": r["i"], "pred": r["pred"], "p_yes": None, "latency_ms": r["latency_ms"]} for r in recs], {
        "system": sysname, "model": model, "revision": None,
        "settings": {"max_tokens": MAX_TOKENS, "concurrency": args.concurrency, "system_prompt": "train.format.SYSTEM" + (" + rubric" if args.rubric else "") + " (cache_control ephemeral)",
                     "rubric_included": args.rubric, "rubric_sha256": rubric_sha256,"temperature": "default (not sent)", "thinking": THINKING[model], "structured_outputs": not args.free, "prices": price,
                     "prices_file_verified_flag": prices["verified"], "max_usd": args.max_usd},
        "timings": {"latency_scope": "API round trip per call incl. network, concurrency %d" % args.concurrency, "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95))},
        "cost_usd": sum(r["cost_usd"] for r in recs),
        "tokens": {k: sum(r[k] for r in recs) for k in ("in", "out", "cache_write", "cache_read")},
        "stop_reason_max_tokens": sum(r["stop_reason"] == "max_tokens" for r in recs),
    })


if __name__ == "__main__":
    main()
