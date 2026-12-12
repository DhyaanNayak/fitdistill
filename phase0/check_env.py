"""Phase 0 environment check: CUDA, Blackwell (sm_120) kernels, bf16, and library versions.

Writes results/phase0_env.json. Exits non-zero if the GPU can't run a real bf16 matmul.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import platform
import shutil
import sys
from pathlib import Path

import torch

RESULTS = Path(__file__).resolve().parents[1] / "results" / "phase0_env.json"
LIBS = ["torch", "transformers", "peft", "trl", "datasets", "accelerate", "bitsandbytes", "unsloth", "vllm"]


def version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def main() -> int:
    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libs": {n: version(n) for n in LIBS},
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "free_disk_gb_home": round(shutil.disk_usage(Path.home()).free / 1e9, 1),
    }
    ok = False
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        info.update(
            gpu=props.name,
            vram_gb=round(props.total_memory / 2**30, 2),
            capability=f"sm_{cap[0]}{cap[1]}",
            arch_list=torch.cuda.get_arch_list(),
            bf16_supported=torch.cuda.is_bf16_supported(),
        )
        # A real kernel launch: fails loudly if the wheel has no sm_120 code.
        a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        info["matmul_ok"] = bool(torch.isfinite((a @ a).float()).all())
        ok = info["matmul_ok"]
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
