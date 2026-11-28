from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def ensure_single_openmp() -> None:
    """On macOS, PyTorch and LightGBM each ship their own OpenMP runtime and abort when both load.

    Pointing the loader at PyTorch's copy makes LightGBM share it. The loader only reads this at
    process start, so the process restarts itself once with the variable set. No-op elsewhere.
    """
    if sys.platform != "darwin":
        return
    torch = importlib.util.find_spec("torch")
    if torch is None or torch.origin is None:
        return
    lib = str(Path(torch.origin).parent / "lib")
    current = os.environ.get("DYLD_LIBRARY_PATH", "")
    if lib in current.split(":"):
        return
    os.environ["DYLD_LIBRARY_PATH"] = f"{lib}:{current}" if current else lib
    os.execv(sys.executable, [sys.executable, *sys.argv])
