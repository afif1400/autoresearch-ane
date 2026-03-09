"""
Infrastructure for autoresearch-ane. Read-only — do not modify.
Handles: bridge compilation, ANE verification, benchmark evaluation.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 300  # 5 minutes per experiment
WARMUP_STEPS = 3   # steps to exclude from timing

BRIDGE_DIR = Path(__file__).parent / "bridge"
LIB_PATH = BRIDGE_DIR / "libane_bridge.dylib"


def ensure_bridge():
    """Compile the ANE bridge if not already built."""
    if LIB_PATH.exists():
        return
    print("Compiling ANE bridge...")
    result = subprocess.run(["make"], cwd=str(BRIDGE_DIR), capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Bridge compilation failed:\n{result.stderr}", file=sys.stderr)
        sys.exit(1)
    print("Bridge compiled successfully.")


def verify_ane():
    """Verify ANE is accessible on this machine."""
    from ane.bridge import init
    try:
        init()
        print("ANE runtime initialized.")
    except Exception as e:
        print(f"ANE not available: {e}", file=sys.stderr)
        sys.exit(1)


def evaluate_throughput(step_times_ms: list[float]) -> dict:
    """Compute throughput metrics from step timings.

    Args:
        step_times_ms: list of per-step times in milliseconds (excluding warmup)
    Returns:
        dict with metrics
    """
    if not step_times_ms:
        return {"ms_per_step": 0, "steps_per_sec": 0, "p50_ms": 0, "p99_ms": 0}

    arr = np.array(step_times_ms)
    return {
        "ms_per_step": float(np.mean(arr)),
        "steps_per_sec": 1000.0 / float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p99_ms": float(np.percentile(arr, 99)),
        "std_ms": float(np.std(arr)),
        "num_steps": len(step_times_ms),
    }


if __name__ == "__main__":
    ensure_bridge()
    verify_ane()
    print("All checks passed. Ready for experiments.")
