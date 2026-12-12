"""Token lengths of the built data under the Qwen3 chat template (prompt + completion), per file and kind.

Tells us whether max_length=2048 truncates anything and what the longest real rows are for the VRAM check.
Writes results/phase0_token_lengths.json (counts and percentiles only, no data).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
MODEL, REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def pct(xs: list[int], q: float) -> int:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    out = {}
    for name in ("train", "valid", "test_silver", "gold"):
        by_kind: dict[str, list[int]] = {}
        for line in (REPO / "data/build" / f"{name}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            msgs = r["prompt"] + r.get("completion", [{"role": "assistant", "content": '{"fit":"no","reason":"off_role"}'}])
            # transformers 5 returns a dict here, so take input_ids explicitly (len() of the dict is 2)
            n = len(tok.apply_chat_template(msgs, tokenize=True, enable_thinking=False, return_dict=True)["input_ids"])
            by_kind.setdefault(r["meta"]["kind"], []).append(n)
        out[name] = {k: {"rows": len(v), "p50": pct(v, 0.5), "p95": pct(v, 0.95), "max": max(v), "over_2048": sum(x > 2048 for x in v)}
                     for k, v in by_kind.items()}
    (REPO / "results/phase0_token_lengths.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    sys.exit(main())
