"""Reproduce every result, table and figure of the revised paper.

The order matters: alpaca_validation.py and revision.py both import (and so re-run)
same_index.py, which writes the original version of tab_var. revision.py runs last so
that the revised tab_var is the one kept.

    python code/run_all.py
"""
import runpy
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

steps = ["analysis.py", "same_index.py"]
if (ROOT / "data_alpaca" / "alpaca_daily_open.csv").exists():
    steps.append("alpaca_validation.py")
else:
    print("data_alpaca/alpaca_daily_open.csv not found: skipping the Alpaca validation "
          "(run code/download_alpaca.py first to include it)")
steps.append("revision.py")

for s in steps:
    print(f"=== {s}")
    for m in ("analysis", "same_index"):  # force a fresh run in each step
        sys.modules.pop(m, None)
    runpy.run_path(str(CODE / s), run_name="__main__")
print("all done")
