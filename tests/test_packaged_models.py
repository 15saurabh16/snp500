"""The packaged LightGBM models verify cleanly. Run in a subprocess: LightGBM and PyTorch (loaded by other tests) abort together on macOS."""

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_package.py"


def test_packaged_models_verify():
    result = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "all checks passed" in result.stdout
