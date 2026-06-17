"""
run_yearly_backtests.py — Temporary script: run yearly backtests 2020-2025.

Runs run_backtest.py once per calendar year and moves the generated log/TSV
files into a dedicated subdirectory so each year's results stay separate.

Output layout:
    data/backtest-results/mag-7/
        2020/   backtest_*.log  trades_*.tsv  trades_*_analytics.tsv
        2021/   ...
        ...
        2025/   ...

Usage:
    python run_yearly_backtests.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

SYMBOLS = [
    "TSLA", "MSFT", "NVDA",
    "AAPL", "AMZN", "GOOG", "META"
]

YEARS    = range(2020, 2026)   # 2020 → 2025 inclusive
OUT_BASE  = Path("data/backtest-results/mag-7")
SIM_DIR   = Path("data/simulation-results")

# ── Per-year runner ───────────────────────────────────────────────────────────

def run_year(year: int) -> None:
    start_date = f"{year}0101"
    end_date   = f"{year + 1}0101"
    out_dir    = OUT_BASE / str(year)
    out_dir.mkdir(parents=True, exist_ok=True)

    sep = "=" * 64
    print(f"\n{sep}")
    print(f"  Year {year}  ({start_date} → {end_date})")
    print(f"  Output → {out_dir}")
    print(f"{sep}\n")

    # Snapshot existing files in data/simulation-results/ before the run so we
    # can identify which files were created by this particular backtest.
    SIM_DIR.mkdir(parents=True, exist_ok=True)
    before: set[Path] = {p for p in SIM_DIR.iterdir() if p.is_file()}

    cmd = [
        sys.executable, "run_backtest.py",
        "--start-date", start_date,
        "--end-date",   end_date,
        "--symbols",    *SYMBOLS,
        "--risk-pct",   "0.5",
        "--log-dir",    str(SIM_DIR),
    ]
    result = subprocess.run(cmd)

    # Move every newly created file into the year's output directory.
    after: set[Path] = {p for p in SIM_DIR.iterdir() if p.is_file()}
    new_files = sorted(after - before)

    for src in new_files:
        dest = out_dir / src.name
        shutil.move(str(src), str(dest))
        print(f"  Saved  {src.name}  →  {dest}")

    if result.returncode != 0:
        print(f"\n  [WARNING] run_backtest.py exited with code {result.returncode} for {year}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Running yearly backtests for {list(YEARS)}")
    print(f"Symbols : {' '.join(SYMBOLS)}")
    print(f"Output  : {OUT_BASE}/")

    for year in YEARS:
        run_year(year)

    sep = "=" * 64
    print(f"\n{sep}")
    print("  All yearly backtests complete.")
    print(f"  Results saved in {OUT_BASE}/")
    print(f"{sep}\n")
