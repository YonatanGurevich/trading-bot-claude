#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# setup.sh — Create a Python 3.12 virtual environment and install all
#             dependencies, including pandas-ta (requires Python >=3.12).
#
# Prerequisites (one-time):
#   pyenv install 3.12.11
#   pyenv local 3.12.11       ← pins this project to 3.12.11
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh
#
# After setup, activate the venv before every session:
#   source .venv/bin/activate
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

VENV_DIR=".venv"
REQUIRED_MINOR=12          # pandas-ta 0.4.x requires Python >=3.12
PYTHON="${PYTHON:-python3}"

echo "==========================================="
echo "  Trading Bot — Environment Setup"
echo "==========================================="

# ── 1. Check Python version ───────────────────────────────────────────────────
PY_VERSION=$("$PYTHON" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PY_MINOR=$("$PYTHON" -c "import sys; print(sys.version_info.minor)")
PY_MAJOR=$("$PYTHON" -c "import sys; print(sys.version_info.major)")

echo "Detected Python $PY_VERSION"

if [ "$PY_MAJOR" -lt 3 ] || [ "$PY_MINOR" -lt "$REQUIRED_MINOR" ]; then
    echo ""
    echo "  ✗ Python $PY_VERSION is too old."
    echo "    pandas-ta requires Python >=3.12."
    echo ""
    echo "  Fix (using pyenv):"
    echo "    pyenv install 3.12.11"
    echo "    pyenv local 3.12.11"
    echo "    ./setup.sh"
    echo ""
    exit 1
fi

echo "  ✓ Python $PY_VERSION — OK"

# ── 2. Create virtual environment ────────────────────────────────────────────
if [ -d "$VENV_DIR" ]; then
    # Check if the existing venv is also Python 3.12+
    VENV_MINOR=$("$VENV_DIR/bin/python" -c "import sys; print(sys.version_info.minor)" 2>/dev/null || echo "0")
    if [ "$VENV_MINOR" -lt "$REQUIRED_MINOR" ]; then
        echo ""
        echo "  Existing venv uses Python 3.$VENV_MINOR (too old)."
        echo "  Removing and rebuilding with Python $PY_VERSION ..."
        rm -rf "$VENV_DIR"
    else
        echo "Virtual environment already exists at $VENV_DIR/ — skipping creation."
    fi
fi

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment at $VENV_DIR/ with Python $PY_VERSION ..."
    "$PYTHON" -m venv "$VENV_DIR"
    echo "Done."
fi

# ── 3. Activate ───────────────────────────────────────────────────────────────
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"
echo "Virtual environment activated."

# ── 4. Upgrade pip ────────────────────────────────────────────────────────────
echo "Upgrading pip..."
pip install --upgrade pip --quiet

# ── 5. Install project dependencies ──────────────────────────────────────────
echo "Installing dependencies from requirements.txt..."
pip install -r requirements.txt --pre

# ── 5b. Git LFS (bar cache Parquet files) ────────────────────────────────────
echo ""
echo "Checking Git LFS..."
if command -v git-lfs >/dev/null 2>&1; then
    git lfs install --local --silent 2>/dev/null || git lfs install --silent 2>/dev/null
    git lfs pull
    echo "  ✓ git-lfs — LFS hooks installed, cached Parquet files pulled"
else
    echo "  ✗ git-lfs not found."
    echo ""
    echo "    Git LFS is used to store bar_cache/ Parquet files in the repo."
    echo "    Install it before cloning or pulling cached data:"
    echo ""
    echo "      macOS:   brew install git-lfs"
    echo "      Ubuntu:  sudo apt install git-lfs"
    echo "      Windows: https://git-lfs.com"
    echo ""
    echo "    Then run:  git lfs install"
    echo "    This is optional — the backtester will rebuild the cache from"
    echo "    IBKR if the Parquet files are missing."
fi

# ── 6. Verify key imports ─────────────────────────────────────────────────────
echo ""
echo "Verifying installations..."

if "$VENV_DIR/bin/python" -c "from ibapi.client import EClient" 2>/dev/null; then
    echo "  ✓ ibapi"
else
    echo "  ✗ ibapi could not be imported."
    echo ""
    echo "    ibapi is the official IBKR Python API and may not be on PyPI."
    echo "    Manual install steps:"
    echo "      1. Download the TWS API from:"
    echo "         https://www.interactivebrokers.com/en/trading/tws.php"
    echo "      2. Navigate to: <download_dir>/source/pythonclient/"
    echo "      3. Run: $VENV_DIR/bin/python setup.py install"
    echo ""
fi

if "$VENV_DIR/bin/python" -c "import pandas_ta; print(f'  ✓ pandas-ta {pandas_ta.__version__}')" 2>/dev/null; then
    :
else
    echo "  ✗ pandas-ta could not be imported."
    echo "    Try:  pip install pandas-ta --pre"
fi

if "$VENV_DIR/bin/python" -c "import pandas; print(f'  ✓ pandas {pandas.__version__}')" 2>/dev/null; then
    :
fi

# ── 7. Print next steps ───────────────────────────────────────────────────────
echo ""
echo "==========================================="
echo "  Setup complete!"
echo "==========================================="
echo ""
echo "Next steps:"
echo "  1. Activate the environment (required each new terminal session):"
echo "     source $VENV_DIR/bin/activate"
echo ""
echo "  2. Edit config.yaml with your TWS connection details."
echo ""
echo "  3. Start TWS / IB Gateway in paper trading mode."
echo ""
echo "  4. Run the backtester:"
echo "     # Quick test with specific symbols:"
echo "     python main.py --start-date 20250101 --end-date 20250228 \\"
echo "                    --symbols AAPL MSFT NVDA"
echo ""
echo "     # Full run (all 20 volatile mega-caps):"
echo "     python main.py --start-date 20250101 --end-date 20250228"
echo ""
