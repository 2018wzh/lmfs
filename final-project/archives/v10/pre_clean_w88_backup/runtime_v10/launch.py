"""Compatibility entry point for the isolated A800 model server only."""
import os
from pathlib import Path
import sys


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Use start_v9_clean_server.sh without arguments")
    script = Path(__file__).resolve().parents[1] / "start_v9_clean_server.sh"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.execvp("bash", ["bash", str(script)])
