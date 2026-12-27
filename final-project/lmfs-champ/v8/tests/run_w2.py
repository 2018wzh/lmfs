"""Run copied-runtime regressions with V7 defaults, then V8 tests with flags on."""

import os
import sys
from pathlib import Path
import pytest

root = Path(__file__).resolve().parents[1]
runtime = root / "runtime"
sprint = root.parent / "v6" / "sprint"
sys.path.insert(0, str(runtime))
sys.dont_write_bytecode = True
import harness, contracts, serving

# Historical tests prepend several different experiment directories.
for pkg in (harness, contracts, serving):
    pkg.__path__ = [str(runtime / pkg.__name__)]
for k in list(os.environ):
    if k.startswith("V8_"):
        del os.environ[k]
os.environ.update(V8_DEFAULT="0", TEST_NATIVE=str(runtime), Z7_IMPORT=str(runtime))
legacy = sorted(
    p for p in (sprint / "final7").glob("test_*.py") if p.stem != "test_native86"
)
if __name__ == "__main__":
    raise SystemExit(
        pytest.main(
            [
                "-q",
                "--tb=short",
                "-p",
                "no:cacheprovider",
                str(sprint / "tests"),
                *map(str, legacy),
                str(root / "tests" / "test_v8.py"),
            ]
        )
    )
