#!/usr/bin/env python3
"""Bootstrap script executed on a Colab GPU VM to install dependencies and sync bayes-plug."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


REPO_URL = "https://github.com/CatfishW/bayes-plug.git"
REPO_DIR = Path("/content/bayes-plug")


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[bootstrap] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main() -> None:
    # 1. Print GPU hardware
    run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"])

    # 2. Clone or update bayes-plug repo
    if REPO_DIR.exists():
        run(["git", "fetch", "origin", "main"], cwd=REPO_DIR)
        run(["git", "reset", "--hard", "origin/main"], cwd=REPO_DIR)
    else:
        run(["git", "clone", REPO_URL, str(REPO_DIR)])

    # 3. Install required packages if missing (fast via uv if present, else pip)
    pkgs = ["transformers>=4.51", "peft>=0.14", "accelerate>=1.0", "datasets>=3.0", "trl>=0.16", "sympy>=1.12", "scipy>=1.11", "safetensors"]
    installer = ["uv", "pip", "install", "--system", "-q"] if subprocess.run(["which", "uv"], capture_output=True).returncode == 0 else [sys.executable, "-m", "pip", "install", "-q"]
    run([*installer, *pkgs])
    run([*installer, "--no-deps", "-e", str(REPO_DIR)])

    # 4. Verify torch CUDA + imports
    import torch, transformers, peft, datasets, trl
    print(
        f"[bootstrap] READY | torch={torch.__version__} cuda={torch.cuda.is_available()} "
        f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} | "
        f"transformers={transformers.__version__} trl={trl.__version__} peft={peft.__version__}",
        flush=True,
    )


if __name__ == "__main__":
    main()
